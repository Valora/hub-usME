"""把第 6、7、8 周训练好的模型包装成可单句调用的推理器。

| 工具 | 来源 | checkpoint | 当时测试集成绩 |
|---|---|---|---|
| 情感分析 | week06 RBT3 全量微调（ChnSentiCorp 酒店评论二分类） | week06/checkpoints/rbt3 | Acc 0.9050 |
| 实体抽取 | week07 RoBERTa-wwm + CRF，解码加 BIO 约束（CLUENER 10 类） | week07/checkpoints/roberta_crf.pt | strict F1 0.8033 |
| 问句匹配 | week08 CrossEncoder · MacBERT（LCQMC，验证集选出的最佳 Cross） | week08/checkpoints/cross_macbert.pt | Acc 0.8606 |

模型结构和预处理照抄训练时的代码，不重新设计：推理口径与训练口径不一致时，
工具给出的结论就不再是当时测出来的那个模型。是否一致由 verify_tools.py 在原测试集上逐条核对。

三个文件里各有一个同名 common.py，直接 import 会互相覆盖，所以把需要的几十行结构定义搬到这里。
"""

import re
import threading
import unicodedata
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent

# ───────────────────────────── week06：情感分类 ─────────────────────────────


def normalize_review(text, max_chars):
    """与 week06/prepare_data.py 相同：NFKC → 去掉全部空白 → 取前 max_chars 个字符。"""
    full = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).strip()
    return full[:max_chars], len(full)


class SentimentModel:
    LABELS = ("负面", "正面")   # week06 标签：0＝负面，1＝正面

    def __init__(self, checkpoint, device, max_chars=200):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.device, self.max_chars = device, max_chars
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def predict(self, texts, batch_size=64):
        """返回每条 {label, label_id, prob_positive, prob_negative, used_chars, total_chars}。"""
        prepared = [normalize_review(t, self.max_chars) for t in texts]
        out = []
        for start in range(0, len(prepared), batch_size):
            chunk = prepared[start:start + batch_size]
            enc = self.tokenizer([t for t, _ in chunk], padding=True, return_tensors="pt").to(self.device)
            # 与训练时的测试口径一致：CUDA 上 bf16 autocast
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                enabled=self.device.type == "cuda"):
                logits = self.model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
            for (text, total), (p_neg, p_pos) in zip(chunk, probs):
                label_id = int(p_pos > p_neg)
                out.append({"label": self.LABELS[label_id], "label_id": label_id,
                            "prob_positive": p_pos, "prob_negative": p_neg,
                            "used_chars": len(text), "total_chars": total})
        return out


# ───────────────────────────── week07：实体抽取 ─────────────────────────────

NER_TYPES = ["address", "book", "company", "game", "government",
             "movie", "name", "organization", "position", "scene"]
NER_TYPE_ZH = {"address": "地址", "book": "书名", "company": "公司", "game": "游戏",
               "government": "政府机构", "movie": "影视作品", "name": "人名",
               "organization": "组织机构", "position": "职位", "scene": "景点"}
NER_LABELS = ["O"] + [f"{p}-{t}" for t in NER_TYPES for p in ("B", "I")]


def _bio_allowed(prev, cur):
    """BIO 合法性：I-x 只能接在 B-x / I-x 之后；prev=None 表示句首。"""
    if not cur.startswith("I-"):
        return True
    return prev is not None and prev != "O" and prev[2:] == cur[2:]


def bio_to_spans(text, tags):
    """与 week07/common.py 相同的宽松解码（约束解码下不会出现非法 I-x）。"""
    spans, start, kind = [], None, None
    for i, tag in enumerate(list(tags) + ["O"]):
        boundary = tag == "O" or tag.startswith("B-") or (tag.startswith("I-") and tag[2:] != kind)
        if boundary and start is not None:
            spans.append({"type": kind, "start": start, "end": i, "text": text[start:i]})
            start, kind = None, None
        if tag != "O" and start is None:
            start, kind = i, tag[2:]
    return spans


def _viterbi(emissions, lengths, trans, start, end):
    """emissions [B,L,C]；与 week07/crf.py 的 viterbi 相同。"""
    batch, length, _ = emissions.shape
    mask = torch.arange(length, device=emissions.device)[None] < torch.as_tensor(lengths, device=emissions.device)[:, None]
    score = start + emissions[:, 0]
    history = []
    for i in range(1, length):
        best, index = (score.unsqueeze(2) + trans.unsqueeze(0)).max(dim=1)
        score = torch.where(mask[:, i, None], best + emissions[:, i], score)
        history.append(index.cpu())
    last = (score + end).argmax(1).tolist()
    paths = []
    for b in range(batch):
        tag, path = last[b], [last[b]]
        for i in range(lengths[b] - 1, 0, -1):
            tag = int(history[i - 1][b, tag])
            path.append(tag)
        paths.append(path[::-1])
    return paths


class _CRF(nn.Module):
    """只保留参数与解码；参数名与 week07 一致，才能直接 load_state_dict。"""

    def __init__(self, num_tags):
        super().__init__()
        self.start = nn.Parameter(torch.zeros(num_tags))
        self.end = nn.Parameter(torch.zeros(num_tags))
        self.trans = nn.Parameter(torch.zeros(num_tags, num_tags))


class _EncoderTagger(nn.Module):
    """week07 EncoderTagger：[CLS] 逐字 token [SEP] → 去掉首尾 → Linear → CRF。"""

    def __init__(self, encoder_dir):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        cfg = AutoConfig.from_pretrained(encoder_dir, local_files_only=True)
        # 权重全部来自 checkpoint，不必先加载一遍预训练权重
        self.encoder = AutoModel.from_config(cfg, attn_implementation="sdpa")
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(cfg.hidden_size, len(NER_LABELS))
        self.crf = _CRF(len(NER_LABELS))

    def emissions(self, input_ids, lengths):
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        attention = (positions[None] < torch.as_tensor(lengths, device=input_ids.device)[:, None] + 2).long()
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention).last_hidden_state
        return self.head(self.dropout(hidden[:, 1:-1])).float()


class NerModel:
    MAX_CHARS = 510   # RoBERTa 最多 512 个位置，减去 [CLS] [SEP]

    def __init__(self, checkpoint, encoder_dir, device):
        from transformers import AutoTokenizer
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_dir, local_files_only=True)
        saved = torch.load(checkpoint, map_location="cpu")
        if saved.get("method") != "roberta_crf":
            raise ValueError(f"期望 roberta_crf 的 checkpoint，实际是 {saved.get('method')}")
        self.model = _EncoderTagger(encoder_dir)
        self.model.load_state_dict(saved["state_dict"])
        self.model.to(device).eval()
        self._cache = {}
        # 约束解码：非法 BIO 转移置为 -inf（week07 中 F1 最高的配置）
        allowed_start = torch.tensor([_bio_allowed(None, b) for b in NER_LABELS])
        allowed = torch.tensor([[_bio_allowed(a, b) for b in NER_LABELS] for a in NER_LABELS])
        self.extra_start = torch.zeros(len(NER_LABELS)).masked_fill(~allowed_start, float("-inf")).to(device)
        self.extra_trans = torch.zeros(allowed.shape).masked_fill(~allowed, float("-inf")).to(device)

    def _char_id(self, char):
        """逐字映射到 id（与 week07 CharEncoder 相同）：一个字恰好一个 token 才用它，否则 [UNK]。"""
        if char not in self._cache:
            pieces = self.tokenizer.tokenize(char)
            self._cache[char] = (self.tokenizer.convert_tokens_to_ids(pieces[0]) if len(pieces) == 1
                                 else self.tokenizer.unk_token_id)
        return self._cache[char]

    @torch.inference_mode()
    def predict(self, texts, batch_size=64):
        """返回每条文本的实体列表 [{type, type_zh, start, end, text}]，end 左闭右开。"""
        for t in texts:
            if not t or len(t) > self.MAX_CHARS:
                raise ValueError(f"文本长度必须在 1 到 {self.MAX_CHARS} 个字符之间")
        out = []
        tok = self.tokenizer
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            lengths = [len(t) for t in chunk]
            ids = torch.full((len(chunk), max(lengths) + 2), tok.pad_token_id, dtype=torch.long)
            for i, text in enumerate(chunk):
                row = [tok.cls_token_id] + [self._char_id(c) for c in text] + [tok.sep_token_id]
                ids[i, :len(row)] = torch.tensor(row)
            ids = ids.to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                enabled=self.device.type == "cuda"):
                emissions = self.model.emissions(ids, lengths)
            crf = self.model.crf
            paths = _viterbi(emissions.float(), lengths, crf.trans + self.extra_trans,
                             crf.start + self.extra_start, crf.end)
            for text, path in zip(chunk, paths):
                spans = bio_to_spans(text, [NER_LABELS[i] for i in path])
                out.append([s | {"type_zh": NER_TYPE_ZH[s["type"]]} for s in spans])
        return out


# ───────────────────────────── week08：问句匹配 ─────────────────────────────


class _CrossEncoder(nn.Module):
    """week08 CrossEncoder：[CLS] s1 [SEP] s2 [SEP] → h[CLS] → Dropout → Linear(H, 2)。"""

    def __init__(self, encoder_dir):
        super().__init__()
        from transformers import BertConfig, BertModel
        cfg = BertConfig.from_pretrained(encoder_dir)
        self.bert = BertModel(cfg, add_pooling_layer=False)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(cfg.hidden_size, 2)

    def score_logits(self, **enc):
        """编码器在 autocast 下跑，分类头固定用 fp32（与 week08 的 score_logits 相同）。"""
        h = self.bert(**enc).last_hidden_state[:, 0]
        with torch.autocast(device_type=h.device.type, enabled=False):
            return self.classifier(h.float())


class SimilarityModel:
    def __init__(self, checkpoint, encoder_dir, device, max_length=128):
        from transformers import BertTokenizerFast
        self.device, self.max_length = device, max_length
        self.tokenizer = BertTokenizerFast.from_pretrained(encoder_dir)
        self.model = _CrossEncoder(encoder_dir)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.model.to(device).eval()

    @torch.inference_mode()
    def predict(self, pairs, batch_size=256):
        """返回每对句子的 P(同义)：fp32 logit 差在 float64 下取 sigmoid，与两类 softmax 等价。"""
        probs = []
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start:start + batch_size]
            enc = self.tokenizer([a for a, _ in chunk], [b for _, b in chunk], padding=True,
                                 truncation=True, max_length=self.max_length,
                                 return_tensors="pt").to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                enabled=self.device.type == "cuda"):
                logits = self.model.score_logits(**enc).double()
            probs.extend(torch.sigmoid(logits[:, 1] - logits[:, 0]).cpu().tolist())
        return probs


# ───────────────────────────── 懒加载 ─────────────────────────────


def resolve_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


class ModelHub:
    """第一次被调用时才加载对应模型。只问计算题时不必把三个编码器都搬上显卡。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = resolve_device(cfg.get("device", "auto"))
        self._models = {}
        self._lock = threading.Lock()

    def _path(self, value):
        return (ROOT / value).resolve()

    def get(self, name):
        with self._lock:
            if name not in self._models:
                t = self.cfg["tools"][name]
                if name == "sentiment":
                    model = SentimentModel(self._path(t["checkpoint"]), self.device, t["max_chars"])
                elif name == "ner":
                    model = NerModel(self._path(t["checkpoint"]), self._path(t["encoder"]), self.device)
                elif name == "similarity":
                    model = SimilarityModel(self._path(t["checkpoint"]), self._path(t["encoder"]),
                                            self.device, t["max_length"])
                else:
                    raise KeyError(name)
                self._models[name] = model
            return self._models[name]

    def loaded(self):
        return sorted(self._models)
