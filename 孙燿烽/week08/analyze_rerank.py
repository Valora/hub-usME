"""精排诊断：CrossEncoder 把第一阶段排第 1 的正确答案挤下去时，新的第 1 名是什么？

LCQMC 的检索标注只来自句对：每个查询平均只有 1.04 个「相关」句子，文档库里其它同义改写
没有标注、一律算不相关。本脚本统计「第一阶段第 1 名正确 → 精排后第 1 名不正确」的查询中，
新第 1 名是被标注过的负例、还是根本没有标注，并按 seed=0 随机抽 14 例（不挑选）写入
results/rerank_cases.json。只读取已训练的模型，不参与任何选择。

  python analyze_rerank.py
"""

import random

import numpy as np
import torch

from common import ROOT, config, cross_scores, encode_texts, load_split, read_json, write_json
from run_retrieval import build_task, load_model, topk_dense


def main():
    cfg = config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K = cfg["retrieval"]["rerank_top_k"]
    retrieval = read_json(ROOT / "results" / "retrieval.json")
    first = retrieval["selected_first_stage"]
    test = load_split("test")
    task = build_task(test)
    labeled = {}
    for r in test:
        labeled[(r["sentence1"], r["sentence2"])] = labeled[(r["sentence2"], r["sentence1"])] = r["label"]

    bi, bi_tok = load_model(first, device)
    vectors = encode_texts(bi, bi_tok, task["corpus"], device,
                           cfg["train"]["eval_batch_size"], cfg["max_length_single"])
    ranked = topk_dense(vectors, task["query_ids"], K, device)
    del bi
    relevant = task["relevant"]
    report = {"first_stage": first, "queries": len(ranked), "cross": {}}

    for method in sorted(retrieval["rerank"]):
        model, tokenizer = load_model(method, device)
        pairs = [(task["queries"][q], task["corpus"][d]) for q in range(len(ranked)) for d in ranked[q]]
        probs = cross_scores(model, tokenizer, pairs, device, cfg["train"]["eval_batch_size"],
                             cfg["max_length_pair"]).reshape(len(ranked), K)
        order = np.argsort(-probs, axis=1, kind="stable")
        reranked = np.take_along_axis(ranked, order, 1)
        lost = [q for q in range(len(ranked)) if ranked[q][0] in relevant[q] and reranked[q][0] not in relevant[q]]
        gained = [q for q in range(len(ranked))
                  if ranked[q][0] not in relevant[q] and reranked[q][0] in relevant[q]]
        status = {"labeled_negative": 0, "unlabeled": 0}
        for q in lost:
            label = labeled.get((task["queries"][q], task["corpus"][reranked[q][0]]))
            status["unlabeled" if label is None else "labeled_negative"] += 1
        entry = {"top1_lost": len(lost), "top1_gained": len(gained), "lost_new_top1": status}
        if method == "cross_bert":
            examples = []
            for q in random.Random(0).sample(lost, min(14, len(lost))):
                gold_rank = list(reranked[q]).index(ranked[q][0]) + 1
                examples.append({"query": task["queries"][q],
                                 "first_stage_top1_relevant": task["corpus"][ranked[q][0]],
                                 "its_prob": float(probs[q][0]), "its_rank_after_rerank": gold_rank,
                                 "cross_top1_unlabeled": task["corpus"][reranked[q][0]],
                                 "cross_top1_prob": float(probs[q][order[q][0]])})
            entry["examples_random_seed0"] = examples
        report["cross"][method] = entry
        print(method, {k: v for k, v in entry.items() if k != "examples_random_seed0"}, flush=True)
        del model
        torch.cuda.empty_cache()
    write_json(ROOT / "results" / "rerank_cases.json", report)


if __name__ == "__main__":
    main()
