"""公共底座：IO、配置、数据、指标与阈值、模型、损失、训练与打分工具、结果协议。

所有方法都把结果写成同一种结构 results/<method>.json：
  val_scores / test_scores 与 data/val.jsonl、data/test.jsonl 逐行对齐（分数越大越像同义），
  阈值只在验证集上选、写进结果文件，测试集只按这个阈值计分一次。
  指标一律由 pair_metrics() 计算；summarize.py 会用保存的分数重算一遍核对。
"""

import hashlib
import importlib.metadata
import json
import platform
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent

BASE_NAMES = {"bert": "bert-base-chinese", "roberta": "RoBERTa-wwm-ext",
              "macbert": "MacBERT-base", "bge": "bge-small-zh-v1.5"}
LOSS_NAMES = {"cosine": "CosineEmbeddingLoss", "triplet": "TripletLoss",
              "cosent": "CoSENT", "infonce": "In-batch InfoNCE"}


def method_name(method):
    """results/<method>.json 的方法键 → 报告里的中文名。"""
    if method == "lexical_bm25":
        return "BM25（字符级，词面基线）"
    if method == "lexical_jaccard":
        return "字符 Jaccard（词面基线）"
    kind, *rest = method.split("_")
    layers = " · 4 层" if rest[-1] == "l4" else ""
    if kind == "bi":
        loss, base = rest[0], rest[1]
        if loss == "zs":
            return f"{BASE_NAMES[base]} 零样本向量（未训练）"
        return f"BiEncoder · {BASE_NAMES[base]} · {LOSS_NAMES[loss]}{layers}"
    if kind == "cross":
        return f"CrossEncoder · {BASE_NAMES[rest[0]]}{layers}"
    raise KeyError(method)


# ───────────────────────────── IO ─────────────────────────────

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def config():
    return read_json(ROOT / "config.json")


def fingerprint(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_dir(key):
    return ROOT / ".cache" / "models" / config()["models"][key]["repo_id"].split("/")[-1]


def load_split(name):
    """name ∈ train / val / test；行结构 {id, sentence1, sentence2, label}。"""
    return read_jsonl(ROOT / "data" / f"{name}.jsonl")


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ───────────────────────────── 指标与阈值 ─────────────────────────────

def pair_metrics(labels, scores, threshold):
    """二分类口径：score >= threshold 判为同义。

    同时报 Acc / F1(weighted) / F1(正例) / AUC —— 课程要求三者并报；
    f1_score 一定显式写 average，避免把 binary 与 weighted 混在一张表里。
    """
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    preds = (scores >= threshold).astype(int)
    return {
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "f1_pos": float(f1_score(labels, preds, average="binary", pos_label=1, zero_division=0)),
        "precision_pos": float(precision_score(labels, preds, zero_division=0)),
        "recall_pos": float(recall_score(labels, preds, zero_division=0)),
        "auc": float(roc_auc_score(labels, scores)),
        "threshold": float(threshold),
        "predicted_pos_rate": float(preds.mean()),
    }


def search_threshold(scores, labels):
    """在验证集上精确搜索使 weighted F1 最大的阈值。

    课程代码在 [0,1] 上等距枚举 101 个点；这里枚举所有可实现的切点
    （排序后相邻两个不同分数的中点），O(n log n)，对任何量纲的打分器都适用（BM25 也行），
    而且不会因为步长 0.01 错过最优切点。返回 (threshold, best_weighted_f1)。
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    n = len(y)
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]
    pos, neg = y.sum(), n - y.sum()
    tp = np.concatenate([[0], np.cumsum(y_sorted)])        # 前 k 个判为正例
    fp = np.concatenate([[0], np.cumsum(1 - y_sorted)])
    fn, tn = pos - tp, neg - fp
    with np.errstate(invalid="ignore", divide="ignore"):
        f1_pos = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f1_neg = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
    f1w = (pos * f1_pos + neg * f1_neg) / n
    valid = np.ones(n + 1, dtype=bool)
    valid[1:n] = s_sorted[:-1] > s_sorted[1:]              # 同分样本不能被切开
    k = int(np.argmax(np.where(valid, f1w, -1.0)))
    if k == 0:
        threshold = float(s_sorted[0]) + 1.0
    elif k == n:
        threshold = float(s_sorted[-1])
    else:
        threshold = float((s_sorted[k - 1] + s_sorted[k]) / 2)
    return threshold, float(f1w[k])


# ───────────────────────────── 模型 ─────────────────────────────

def load_tokenizer(base):
    from transformers import BertTokenizerFast
    return BertTokenizerFast.from_pretrained(model_dir(base))


def _load_bert(base, num_layers):
    import transformers
    from transformers import BertConfig, BertModel
    cfg = BertConfig.from_pretrained(model_dir(base))
    if num_layers:
        cfg.num_hidden_layers = num_layers   # 只加载前 N 层权重（课程的限层加速做法）
    previous = transformers.logging.get_verbosity()
    transformers.logging.set_verbosity_error()   # 丢弃 pooler / MLM 头的提示不是错误
    bert = BertModel.from_pretrained(model_dir(base), config=cfg, add_pooling_layer=False)
    transformers.logging.set_verbosity(previous)
    return bert


def build_biencoder(base, num_layers=None):
    import torch.nn as nn
    import torch.nn.functional as F

    class BiEncoder(nn.Module):
        """Siamese 双塔：共享 BERT → 池化 → L2 归一化。归一化后余弦 = 点积，可直接做向量检索。"""

        def __init__(self):
            super().__init__()
            self.bert = _load_bert(base, num_layers)
            self.pool = config()["models"][base]["pool"]

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            h = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).last_hidden_state
            if self.pool == "cls":
                v = h[:, 0]
            else:
                m = attention_mask.unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            return F.normalize(v.float(), dim=-1)

    return BiEncoder()


def build_crossencoder(base, num_layers=None):
    import torch.nn as nn

    class CrossEncoder(nn.Module):
        """交互型：[CLS] s1 [SEP] s2 [SEP] 整体过 BERT → h[CLS] → Dropout → Linear(H, 2)。"""

        def __init__(self):
            super().__init__()
            self.bert = _load_bert(base, num_layers)
            self.dropout = nn.Dropout(0.1)
            self.classifier = nn.Linear(self.bert.config.hidden_size, 2)

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            h = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).last_hidden_state
            return self.classifier(self.dropout(h[:, 0])).float()

        def score_logits(self, input_ids, attention_mask, token_type_ids=None):
            """推理专用（需 eval 模式）：编码器沿用 autocast，分类头在 fp32 计算。
            bf16 logits 只有约 3 位有效数字，测试集 12,500 对只剩 3,364 个不同概率、最大同分组 70 对，
            分类指标几乎不变，但精排时大量候选同分、名次退化成第一阶段顺序。"""
            import torch
            h = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).last_hidden_state[:, 0]
            with torch.autocast(device_type=h.device.type, enabled=False):
                return self.classifier(h.float())

    return CrossEncoder()


# ───────────────────────────── 损失 ─────────────────────────────

def cosine_loss(cos, labels, margin):
    """CosineEmbeddingLoss（课程默认）：正例 1−cos；负例 max(0, cos−margin)。"""
    import torch
    pos = 1 - cos
    neg = torch.clamp(cos - margin, min=0)
    return torch.where(labels == 1, pos, neg).mean()


def cosent_loss(cos, labels, scale):
    """CoSENT：log(1 + Σ_{i 正, j 负} exp(λ·(cos_j − cos_i)))。

    只要求 batch 内「每个正例对的相似度高于每个负例对」，直接优化排序，
    与推理时「一个全局阈值切开正负」的用法一致；不规定正负例要落到哪个绝对值。
    """
    import torch
    s = cos * scale
    diff = s[None, :] - s[:, None]                       # diff[i, j] = s_j − s_i
    mask = (labels[:, None] == 1) & (labels[None, :] == 0)
    diff = diff.masked_fill(~mask, float("-inf"))
    return torch.logsumexp(torch.cat([diff.new_zeros(1), diff.flatten()]), dim=0)


def triplet_loss(a, p, n, margin):
    """TripletLoss（课程第二种）：max(0, d(a,p) − d(a,n) + margin)，d 为单位球面上的欧氏距离。"""
    import torch.nn.functional as F
    return F.triplet_margin_loss(a, p, n, margin=margin)


def infonce_loss(a, p, n, scale, pos_texts=None):
    """In-batch 负例 InfoNCE：anchor_i 的候选是 batch 内全部 positive + 全部 hard negative，
    正确答案是 p_i。batch=64 时每个 anchor 有 1 个正例、127 个负例（课程 ARCHITECTURE §8 的方向）。

    pos_texts 给出时，把与 p_i 文本相同的其他候选屏蔽掉，避免同一句话在 batch 里重复时被当成负例。
    """
    import torch
    import torch.nn.functional as F
    cand = torch.cat([p, n], dim=0)
    logits = scale * a @ cand.T
    if pos_texts is not None:
        bsz = len(pos_texts)
        same = torch.tensor([[pos_texts[i] == pos_texts[j] and i != j for j in range(bsz)]
                             for i in range(bsz)], device=a.device)
        logits[:, :bsz] = logits[:, :bsz].masked_fill(same, float("-inf"))
    return F.cross_entropy(logits, torch.arange(len(a), device=a.device))


# ───────────────────────────── 打分（推理） ─────────────────────────────

def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def encode_texts(model, tokenizer, texts, device, batch_size=256, max_length=64):
    """把一批句子编码成 L2 归一化向量（按长度排序分批，减少 padding），返回 float32 [N, H]。"""
    import torch
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), 0), dtype=np.float32)
    chunks = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt").to(device)
            chunks.append(model(**enc).cpu().numpy())
    if chunks:
        stacked = np.concatenate(chunks)
        out = np.zeros_like(stacked)
        out[order] = stacked
    return out


def bi_scores(model, tokenizer, rows, device, cfg):
    """每对句子的余弦相似度；句子先去重再编码（检索场景里文档向量本来就是预计算的）。"""
    texts = sorted({r["sentence1"] for r in rows} | {r["sentence2"] for r in rows})
    index = {t: i for i, t in enumerate(texts)}
    vecs = encode_texts(model, tokenizer, texts, device, cfg["train"]["eval_batch_size"],
                        cfg["max_length_single"])
    a = vecs[[index[r["sentence1"]] for r in rows]]
    b = vecs[[index[r["sentence2"]] for r in rows]]
    return (a * b).sum(1)


def cross_scores(model, tokenizer, pairs, device, batch_size=256, max_length=128):
    """CrossEncoder 对每个 (s1, s2) 输出 P(同义)，即 softmax 后第 1 类概率。
    用 fp32 分类头的 logit 差在 float64 下取 sigmoid（与两类 softmax 等价），避免高置信区间同分。"""
    import torch
    model.eval()
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    probs = np.zeros(len(pairs), dtype=np.float64)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            enc = tokenizer([pairs[i][0] for i in idx], [pairs[i][1] for i in idx], padding=True,
                            truncation=True, max_length=max_length, return_tensors="pt").to(device)
            logits = model.score_logits(**enc).double()
            probs[idx] = torch.sigmoid(logits[:, 1] - logits[:, 0]).cpu().numpy()
    return probs


def timed(fn, *args, **kwargs):
    _sync()
    start = time.perf_counter()
    value = fn(*args, **kwargs)
    _sync()
    return value, time.perf_counter() - start


# ───────────────────────────── 训练工具 ─────────────────────────────

def make_optimizer(model, lr, weight_decay, total_steps, warmup_ratio, head_lr_mult=1.0):
    """AdamW + 线性 warmup/衰减；bias 与 LayerNorm 不做 weight decay；
    CrossEncoder 的分类头用 head_lr_mult 倍学习率（课程同样做法：头 ×5）。"""
    import torch
    from transformers import get_linear_schedule_with_warmup
    groups = {}
    for name, param in model.named_parameters():
        decay = 0.0 if name.endswith("bias") or "LayerNorm" in name else weight_decay
        head = not name.startswith("bert.")
        groups.setdefault((decay, head), []).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": ps, "weight_decay": d, "lr": lr * (head_lr_mult if h else 1.0)}
         for (d, h), ps in groups.items()], lr=lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * warmup_ratio), total_steps)
    return optimizer, scheduler


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def fit(model, n_items, batch_loss, evaluate, cfg, ckpt_path, seed, head_lr_mult=1.0, log_every=50):
    """通用训练循环（BiEncoder / CrossEncoder 共用）。

    batch_loss(indices) → 标量 loss（在 bf16 autocast 内调用）；
    evaluate() → (选点指标, 记录 dict)，每个 epoch 评估 evals_per_epoch 次，
    选点指标最高的那一次的权重存到 ckpt_path。训练计时不含验证时间。
    """
    import torch
    t = cfg["train"]
    bs = t["batch_size"]
    steps_per_epoch = -(-n_items // bs)
    total_steps = steps_per_epoch * t["epochs"]
    optimizer, scheduler = make_optimizer(model, t["lr"], t["weight_decay"], total_steps,
                                          t["warmup_ratio"], head_lr_mult)
    eval_at = {round(k * steps_per_epoch / t["evals_per_epoch"]) for k in range(1, t["evals_per_epoch"] + 1)}
    rng = np.random.default_rng(seed)
    use_amp = torch.cuda.is_available()
    if use_amp:
        torch.cuda.reset_peak_memory_stats()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    history, steps_log, pending = [], [], []
    best, train_seconds, eval_seconds, global_step = None, 0.0, 0.0, 0
    for epoch in range(1, t["epochs"] + 1):
        perm = rng.permutation(n_items)
        model.train()
        _sync()
        tick = time.perf_counter()
        for step in range(1, steps_per_epoch + 1):
            idx = perm[(step - 1) * bs: step * bs]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = batch_loss(idx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            pending.append(loss.detach())
            if global_step % log_every == 0:
                steps_log.append({"step": global_step, "epoch": epoch,
                                  "loss": float(torch.stack(pending).float().mean()),
                                  "lr": scheduler.get_last_lr()[0]})
                pending = []
            if step in eval_at:
                _sync()
                train_seconds += time.perf_counter() - tick
                start = time.perf_counter()
                value, info = evaluate()
                eval_seconds += time.perf_counter() - start
                record = {"step": global_step, "epoch": round(epoch - 1 + step / steps_per_epoch, 3),
                          "select_value": value, **info}
                history.append(record)
                improved = best is None or value > best["select_value"]
                if improved:
                    best = record
                    torch.save(model.state_dict(), ckpt_path)
                print(f"  step {global_step}/{total_steps} epoch {record['epoch']:.2f} "
                      f"select={value:.4f}{' *' if improved else ''} {info}", flush=True)
                model.train()
                tick = time.perf_counter()
    return {"history": history, "steps": steps_log, "selected": best,
            "train_seconds": round(train_seconds, 1), "eval_seconds": round(eval_seconds, 1),
            "total_steps": total_steps, "steps_per_epoch": steps_per_epoch,
            "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if use_amp else 0.0}


def environment():
    import torch
    packages = ["torch", "numpy", "transformers", "tokenizers", "scikit-learn", "scipy",
                "pyarrow", "huggingface-hub", "matplotlib"]
    versions = {}
    for p in packages:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = None
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": versions,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cuda": torch.version.cuda,
    }


# ───────────────────────────── 结果协议 ─────────────────────────────

def save_result(method, *, val_scores, test_scores, threshold, decision, settings=None,
                history=None, selected=None, cost=None, extra=None):
    """decision 说明阈值来源：'val_search'（验证集搜出）或 'argmax'（CrossEncoder 的 0.5）。"""
    val, test = load_split("val"), load_split("test")
    if len(val_scores) != len(val) or len(test_scores) != len(test):
        raise ValueError("分数条数与 val/test 不一致")
    val_scores = [float(x) for x in val_scores]
    test_scores = [float(x) for x in test_scores]
    result = {
        "method": method, "name": method_name(method),
        "decision": decision, "threshold": float(threshold),
        "metrics": {
            "val": pair_metrics([r["label"] for r in val], val_scores, threshold),
            "test": pair_metrics([r["label"] for r in test], test_scores, threshold),
        },
        "config": config(), "settings": settings or {},
        "split_sha256": {name: fingerprint(load_split(name)) for name in ("val", "test")},
        "environment": environment(),
        "cost": cost or {}, "selected": selected, "history": history or [],
        "extra": extra or {},
        "val_scores": val_scores, "test_scores": test_scores,
    }
    write_json(ROOT / "results" / f"{method}.json", result)
    m = result["metrics"]["test"]
    print(f"{method}: test acc={m['accuracy']:.4f} f1w={m['f1_weighted']:.4f} "
          f"f1pos={m['f1_pos']:.4f} auc={m['auc']:.4f} thr={threshold:.4f} ({decision})", flush=True)
    return result
