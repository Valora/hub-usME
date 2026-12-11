"""第 6、7、8 周模型的工具函数：参数校验 → 调 ModelHub 推理 → 用 messages.py 写成给模型看的结果。

模型输出的是概率和下标，模型（LLM）要的是「结论 + 依据 + 适用范围」。
这一层负责翻译，并且把训练时的适用范围（酒店评论、CLUENER 10 类、LCQMC 问句）写进返回，
否则 LLM 会把一个酒店评论分类器的输出当成任意文本的情感真相。
"""

from .messages import empty_block, num, ok_block, param_block, result
from .models import NER_TYPE_ZH, NerModel

SENTIMENT_SOURCE = "week06 RBT3 在 ChnSentiCorp 酒店评论上微调的二分类模型（测试集 Acc 0.905）"
NER_SOURCE = "week07 RoBERTa-wwm + CRF + BIO 约束解码，CLUENER 10 类（测试集 strict F1 0.803）"
SIMILARITY_SOURCE = "week08 CrossEncoder · MacBERT，在 LCQMC 问句对上训练（测试集 Acc 0.861）"

MAX_ENTITIES_SHOWN = 30


def _text_arg(tool, field, value, example, max_chars=None):
    """统一的文本参数检查：返回 (清洗后的文本, None) 或 (None, 参数错误结果)。"""
    if not isinstance(value, str) or not value.strip():
        return None, result(False, param_block(tool, field, "非空字符串", value, example), "param_error")
    text = value.strip()
    if max_chars and len(text) > max_chars:
        content = param_block(tool, field, f"不超过 {max_chars} 个字符的文本", f"<{len(text)} 个字符>", example)
        content += f"\n提示：可以按句号把文本切成几段，每段不超过 {max_chars} 字，分别调用。"
        return None, result(False, content, "param_error")
    return text, None


def analyze_sentiment(hub, text):
    text, err = _text_arg("analyze_sentiment", "text", text,
                          '{"text": "房间干净，前台服务很热情"}')
    if err:
        return err
    out = hub.get("sentiment").predict([text], batch_size=1)[0]
    p_pos = out["prob_positive"]
    confident = abs(p_pos - 0.5) >= 0.3
    lines = [f"P(正面) = {num(p_pos)}，P(负面) = {num(out['prob_negative'])}；"
             + ("置信度高。" if confident else "概率接近 0.5，模型不确定，回答时请说明这一点。")]
    if out["used_chars"] < out["total_chars"]:
        lines.append(f"输入共 {out['total_chars']} 字，模型只读了前 {out['used_chars']} 字（训练时的截断长度）。")
    note = "适用范围：模型只在中文酒店评论上训练，对其他领域或非中文文本的判断仅供参考。"
    data = {"label": out["label"], "prob_positive": p_pos, "used_chars": out["used_chars"],
            "total_chars": out["total_chars"]}
    return result(True, ok_block("情感分析", f"结论：{out['label']}", lines, SENTIMENT_SOURCE, note), data=data)


def extract_entities(hub, text):
    text, err = _text_arg("extract_entities", "text", text,
                          '{"text": "张伟在北京的腾讯公司工作"}', max_chars=NerModel.MAX_CHARS)
    if err:
        return err
    ents = hub.get("ner").predict([text], batch_size=1)[0]
    types = "、".join(NER_TYPE_ZH.values())
    if not ents:
        content = empty_block("实体抽取", f"在这段 {len(text)} 字的文本中没有识别出任何实体",
                              [f"文本里确实没有这 10 类实体（{types}）",
                               "实体写法与训练语料差异较大，模型没认出来"],
                              ["直接告诉用户没有找到", "不要自己补充工具没有给出的实体"])
        return result(True, content, "empty", data={"entities": []})
    lines = []
    for e in ents[:MAX_ENTITIES_SHOWN]:
        lines.append(f"- {e['type_zh']}：{e['text']}（位置 {e['start']}–{e['end']}）")
    if len(ents) > MAX_ENTITIES_SHOWN:
        lines.append(f"……共 {len(ents)} 个，只列出前 {MAX_ENTITIES_SHOWN} 个。")
    counts = {}
    for e in ents:
        counts[e["type_zh"]] = counts.get(e["type_zh"], 0) + 1
    summary = "、".join(f"{k} {v} 个" for k, v in counts.items())
    note = f"只识别这 10 类：{types}；不在其中的类别（如日期、数字、产品）不会被抽出。位置按字符计，左闭右开。"
    return result(True, ok_block("实体抽取", f"共 {len(ents)} 个实体（{summary}）", lines, NER_SOURCE, note),
                  data={"entities": ents})


def text_similarity(hub, sentence1, sentence2, threshold=0.5):
    example = '{"sentence1": "花呗怎么还款", "sentence2": "花呗如何还钱"}'
    s1, err = _text_arg("text_similarity", "sentence1", sentence1, example)
    if err:
        return err
    s2, err = _text_arg("text_similarity", "sentence2", sentence2, example)
    if err:
        return err
    model = hub.get("similarity")
    prob = model.predict([(s1, s2)], batch_size=1)[0]
    same = prob >= threshold
    lines = [f"P(同义) = {num(prob)}，判定阈值 {threshold}。"]
    n_tokens = len(model.tokenizer(s1, s2)["input_ids"])
    if n_tokens > model.max_length:
        lines.append(f"两句合计 {n_tokens} 个 token，超过 {model.max_length}，超出部分被截断。")
    note = "适用范围：判断两个问句是否在问同一件事（意图是否相同），不是一般意义上的「话题相关」。"
    head = "结论：两句是同义问句" if same else "结论：两句不是同义问句"
    return result(True, ok_block("问句匹配", head, lines, SIMILARITY_SOURCE, note),
                  data={"same": same, "prob": prob})
