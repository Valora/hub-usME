"""用训练好的模型做两件事（课程 service 的 match / search 两个接口的最小版）：

  # 判重：两句是否同义（BiEncoder 余弦 + 验证集阈值；CrossEncoder 概率 + argmax）
  python match.py --s1 "花呗怎么还款" --s2 "花呗如何还钱"

  # 相似问检索：在 LCQMC 测试集 23,557 句里找最像的句子，Bi 召回 Top-K → Cross 精排
  python match.py --query "怎么提高借呗额度" --top 5

默认使用 summarize.py 在验证集上选出的最佳 BiEncoder / CrossEncoder，可用 --bi / --cross 指定。
"""

import argparse

import numpy as np
import torch

from common import ROOT, config, cross_scores, encode_texts, load_split, read_json
from run_retrieval import load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s1")
    parser.add_argument("--s2")
    parser.add_argument("--query")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--recall", type=int, default=50, help="BiEncoder 召回的候选数")
    parser.add_argument("--bi")
    parser.add_argument("--cross")
    args = parser.parse_args()
    if not (args.query or (args.s1 and args.s2)):
        parser.error("需要 --s1 与 --s2，或 --query")
    cfg = config()
    best = read_json(ROOT / "results" / "summary.json")["best"]
    bi_name, cross_name = args.bi or best["best_bi"], args.cross or best["best_cross"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bi, bi_tok = load_model(bi_name, device)
    cross, cross_tok = load_model(cross_name, device)
    bi_threshold = read_json(ROOT / "results" / f"{bi_name}.json")["threshold"]

    if args.s1 and args.s2:
        vecs = encode_texts(bi, bi_tok, [args.s1, args.s2], device)
        cos = float(vecs[0] @ vecs[1])
        prob = float(cross_scores(cross, cross_tok, [(args.s1, args.s2)], device)[0])
        print(f"BiEncoder  {bi_name}: cos={cos:.4f}  阈值={bi_threshold:.4f}  → {'同义' if cos >= bi_threshold else '不同义'}")
        print(f"CrossEncoder {cross_name}: P(同义)={prob:.4f}  → {'同义' if prob >= 0.5 else '不同义'}")

    if args.query:
        test = load_split("test")
        corpus = sorted({r["sentence1"] for r in test} | {r["sentence2"] for r in test} - {args.query})
        vecs = encode_texts(bi, bi_tok, corpus + [args.query], device,
                            cfg["train"]["eval_batch_size"], cfg["max_length_single"])
        sims = vecs[:-1] @ vecs[-1]
        recalled = np.argsort(-sims)[:args.recall]
        probs = cross_scores(cross, cross_tok, [(args.query, corpus[i]) for i in recalled], device)
        order = np.argsort(-probs, kind="stable")[:args.top]
        print(f"\n查询：{args.query}（文档库 {len(corpus):,} 句，Bi 召回 {args.recall} → Cross 精排）")
        for rank, j in enumerate(order, 1):
            i = recalled[j]
            print(f"  {rank}. P={probs[j]:.3f}  cos={sims[i]:.3f}  (Bi 名次 {j + 1:>2})  {corpus[i]}")


if __name__ == "__main__":
    main()
