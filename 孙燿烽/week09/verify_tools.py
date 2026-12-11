"""核对工具包装后的模型与当时训练出来的模型是否一致。

做法：用 tools/models.py 的推理器（也就是 Agent 调用工具时走的同一段代码）
把第 6、7、8 周的原测试集重新预测一遍，与当时保存的逐条预测比对，并重算指标。

如果包装时预处理或结构写错（截断长度不同、漏了约束解码、分类头精度不同……），
工具照样能跑、照样返回一个像模像样的结论，只是不再是当时测出来的那个模型。
所以这一步必须先过，后面的工具调用评测才有意义。

每个模型跑两种批次：
  - reproduce：与训练时测试口径相同的批次组成，应与当时的逐条预测完全一致；
  - single：一次一条（batch=1），即 Agent 调用工具时的实际口径。
    bf16 下批内 padding 长度会改变数值，少数贴近决策边界的样本可能翻转，这里如实统计。

  python verify_tools.py            # 结果写入 results/tool_verification.json
"""

import time

import torch

from common import config, environment, read_json, read_jsonl, resolve, write_json
from tools.models import ModelHub


def macro_f1(y_true, y_pred, classes=(0, 1)):
    f1s = []
    for c in classes:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(f1s)


def timed(fn, *args):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn(*args)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, time.perf_counter() - start


def verify_sentiment(hub, cfg, batch_size):
    ref = read_json(resolve(cfg["reference"]["result"]))
    rows = read_jsonl(resolve(cfg["reference"]["test"]))
    recorded = {p["id"]: p["pred"] for p in ref["predictions"]}
    preds, seconds = timed(hub.get("sentiment").predict, [r["text"] for r in rows], batch_size)
    y_true = [r["label"] for r in rows]
    y_pred = [p["label_id"] for p in preds]
    same = sum(recorded[r["id"]] == p for r, p in zip(rows, y_pred))
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(rows)
    return {
        "tool": "analyze_sentiment", "source": "week06 RBT3 全量微调", "n": len(rows),
        "batch_size": batch_size, "agree_with_recorded": same,
        "accuracy": acc, "recorded_accuracy": ref["metrics"]["accuracy"],
        "macro_f1": macro_f1(y_true, y_pred), "recorded_macro_f1": ref["metrics"]["macro_f1"],
        "seconds": seconds,
    }


def verify_ner(hub, cfg, batch_size):
    ref = read_json(resolve(cfg["reference"]["result"]))
    rows = read_jsonl(resolve(cfg["reference"]["test"]))
    recorded = {p["id"]: {(e["type"], e["start"], e["end"]) for e in p["entities"]} for p in ref["predictions"]}
    preds, seconds = timed(hub.get("ner").predict, [r["text"] for r in rows], batch_size)
    tp = fp = fn = same = 0
    for row, ents in zip(rows, preds):
        pred = {(e["type"], e["start"], e["end"]) for e in ents}
        gold = {(e["type"], e["start"], e["end"]) for e in row["entities"]}
        tp, fp, fn = tp + len(pred & gold), fp + len(pred - gold), fn + len(gold - pred)
        same += pred == recorded[row["id"]]
    p, r = tp / (tp + fp), tp / (tp + fn)
    return {
        "tool": "extract_entities", "source": "week07 RoBERTa-wwm + CRF + 约束解码", "n": len(rows),
        "batch_size": batch_size, "agree_with_recorded": same,
        "strict_f1": 2 * p * r / (p + r), "recorded_strict_f1": ref["metrics"]["strict"]["f1"],
        "seconds": seconds,
    }


def verify_similarity(hub, cfg, batch_size):
    ref = read_json(resolve(cfg["reference"]["result"]))
    rows = read_jsonl(resolve(cfg["reference"]["test"]))
    pairs = [(r["sentence1"], r["sentence2"]) for r in rows]
    # week08 的 cross_scores 先按两句总长排序再分批；复现时用同样的顺序
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    sorted_probs, seconds = timed(hub.get("similarity").predict, [pairs[i] for i in order], batch_size)
    probs = [0.0] * len(pairs)
    for i, p in zip(order, sorted_probs):
        probs[i] = p
    thr = cfg["threshold"]
    recorded = ref["test_scores"]
    same = sum((a >= thr) == (b >= thr) for a, b in zip(probs, recorded))
    acc = sum((p >= thr) == bool(r["label"]) for p, r in zip(probs, rows)) / len(rows)
    return {
        "tool": "text_similarity", "source": "week08 CrossEncoder · MacBERT", "n": len(rows),
        "batch_size": batch_size, "agree_with_recorded": same,
        "max_abs_prob_diff": max(abs(a - b) for a, b in zip(probs, recorded)),
        "accuracy": acc, "recorded_accuracy": ref["metrics"]["test"]["accuracy"],
        "seconds": seconds,
    }


# 训练时测试集的批大小：week06 encoder_batch_size、week07 encoder.batch_size、week08 eval_batch_size
REPRODUCE = {"sentiment": 32, "ner": 32, "similarity": 256}


def main():
    cfg = config()
    hub = ModelHub(cfg)
    report = {"device": str(hub.device), "environment": environment(), "checks": []}
    for name, fn in (("sentiment", verify_sentiment), ("ner", verify_ner), ("similarity", verify_similarity)):
        for mode, batch_size in (("reproduce", REPRODUCE[name]), ("single", 1)):
            item = {"mode": mode} | fn(hub, cfg["tools"][name], batch_size)
            report["checks"].append(item)
            shown = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in item.items()}
            print(shown, flush=True)
    write_json(resolve("results/tool_verification.json"), report)


if __name__ == "__main__":
    main()
