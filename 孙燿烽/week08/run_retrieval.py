"""检索评测：BM25 / BiEncoder 召回 Top-K → CrossEncoder 精排（课程「Bi 召回 + Cross 精排」的落地）。

检索集从 val / test 句对构造（各自独立，不跨集合）：
  文档库 = 该集合全部去重句子（test 23,557 句）；
  查询   = 正例句对中的 sentence1（去重）；相关文档 = 与查询构成正例句对的句子（双向）；
  查询本身从候选中排除。
LCQMC 只标注了成对关系，库里可能还有「其实同义但没被配对」的句子，它们会被算成未命中，
所以绝对数值是下界，主要用于方法之间的比较。

第一阶段在验证集上按 MRR@10 选出（只看 val），再用每个 CrossEncoder 对它的 Top-K 重排。
"""

import time
from collections import defaultdict

import numpy as np
import torch

from common import (ROOT, build_biencoder, build_crossencoder, config, cross_scores, encode_texts, load_split,
                    load_tokenizer, read_json, timed, write_json)
from run_lexical import BM25


def build_task(rows):
    corpus = sorted({r["sentence1"] for r in rows} | {r["sentence2"] for r in rows})
    index = {t: i for i, t in enumerate(corpus)}
    relevant = defaultdict(set)
    for r in rows:
        if r["label"] == 1:
            relevant[r["sentence1"]].add(index[r["sentence2"]])
            relevant[r["sentence2"]].add(index[r["sentence1"]])
    queries = sorted({r["sentence1"] for r in rows if r["label"] == 1})
    return {"corpus": corpus, "queries": queries, "query_ids": [index[q] for q in queries],
            "relevant": [relevant[q] for q in queries]}


def first_relevant_rank(ranked, relevant):
    """返回第一个相关文档的名次（1 起）；Top-K 内没有则为 0。"""
    for rank, doc in enumerate(ranked, start=1):
        if doc in relevant:
            return rank
    return 0


def retrieval_metrics(ranks, ks):
    ranks = np.asarray(ranks)
    hit = lambda k: float(((ranks > 0) & (ranks <= k)).mean())
    mrr = np.where((ranks > 0) & (ranks <= 10), 1.0 / np.maximum(ranks, 1), 0.0).mean()
    return {"n_queries": int(len(ranks)), **{f"hit@{k}": hit(k) for k in ks}, "mrr@10": float(mrr)}


def topk_dense(vectors, query_ids, k, device):
    """向量已 L2 归一化：内积 = 余弦。分块算查询 × 文档库的相似度并排除查询自身。"""
    docs = torch.from_numpy(vectors).to(device)
    out = []
    for start in range(0, len(query_ids), 1024):
        qid = torch.tensor(query_ids[start:start + 1024], device=device)
        sims = docs[qid] @ docs.T
        sims[torch.arange(len(qid), device=device), qid] = float("-inf")
        out.append(sims.topk(k, dim=1).indices.cpu().numpy())
    return np.concatenate(out)


def topk_bm25(task, k):
    bm25 = BM25(task["corpus"])
    docs = bm25.docs(task["corpus"]).T.tocsc()
    q = bm25.queries(task["queries"])
    out = []
    for start in range(0, len(task["queries"]), 512):
        sims = (q[start:start + 512] @ docs).toarray()
        sims[np.arange(sims.shape[0]), task["query_ids"][start:start + 512]] = -np.inf
        part = np.argpartition(-sims, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sims, part, 1), axis=1, kind="stable")
        out.append(np.take_along_axis(part, order, 1))
    return np.concatenate(out)


def evaluate_ranking(task, ranked, ks):
    ranks = [first_relevant_rank(r, rel) for r, rel in zip(ranked, task["relevant"])]
    return retrieval_metrics(ranks, ks), ranks


def load_model(method, device):
    settings = read_json(ROOT / "results" / f"{method}.json")["settings"]
    layers = settings["layers"] if method.endswith("_l4") else None
    if method.startswith("bi_"):
        model = build_biencoder(settings["base"], layers)
    else:
        model = build_crossencoder(settings["base"], layers)
    if not settings.get("zero_shot"):
        model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{method}.pt", map_location="cpu"))
    return model.to(device).eval(), load_tokenizer(settings["base"])


def main():
    cfg = config()
    rcfg = cfg["retrieval"]
    K, ks = rcfg["rerank_top_k"], rcfg["ks"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks = {name: build_task(load_split(name)) for name in ("val", "test")}
    methods = sorted(p.stem for p in (ROOT / "results").glob("*.json")
                     if p.stem.startswith(("bi_", "cross_")))
    bi_methods = [m for m in methods if m.startswith("bi_")]
    cross_methods = [m for m in methods if m.startswith("cross_")]
    report = {"setup": {name: {"corpus": len(t["corpus"]), "queries": len(t["queries"]),
                               "avg_relevant": float(np.mean([len(r) for r in t["relevant"]]))}
                        for name, t in tasks.items()},
              "top_k": K, "first_stage": {}, "rerank": {}, "rerank_depth": {}}
    candidates, test_ranks = {}, {}

    for name, task in tasks.items():
        ranked, seconds = timed(topk_bm25, task, K)
        metrics, ranks = evaluate_ranking(task, ranked, ks)
        report["first_stage"].setdefault("lexical_bm25", {})[name] = {
            **metrics, "seconds": round(seconds, 2)}
        if name == "test":
            test_ranks["lexical_bm25"] = ranks
        print("lexical_bm25", name, metrics, flush=True)

    for method in bi_methods:
        model, tokenizer = load_model(method, device)
        for name, task in tasks.items():
            start = time.perf_counter()
            vectors = encode_texts(model, tokenizer, task["corpus"], device,
                                   cfg["train"]["eval_batch_size"], cfg["max_length_single"])
            encode_seconds = time.perf_counter() - start
            ranked, search_seconds = timed(topk_dense, vectors, task["query_ids"], K, device)
            metrics, ranks = evaluate_ranking(task, ranked, ks)
            report["first_stage"].setdefault(method, {})[name] = {
                **metrics, "encode_corpus_seconds": round(encode_seconds, 2),
                "search_seconds": round(search_seconds, 3)}
            candidates[(method, name)] = ranked
            if name == "test":
                test_ranks[method] = ranks
            print(method, name, metrics, flush=True)
        del model
        torch.cuda.empty_cache()

    # 只看验证集选第一阶段；平局取方法名靠前者，保证可复现
    first = max(bi_methods, key=lambda m: (report["first_stage"][m]["val"]["mrr@10"], m))
    report["selected_first_stage"] = first
    print("first stage (by val MRR@10):", first, flush=True)

    for method in cross_methods:
        model, tokenizer = load_model(method, device)
        for name, task in tasks.items():
            ranked = candidates[(first, name)]
            pairs = [(task["queries"][qi], task["corpus"][d]) for qi in range(len(ranked)) for d in ranked[qi]]
            probs, seconds = timed(cross_scores, model, tokenizer, pairs, device,
                                   cfg["train"]["eval_batch_size"], cfg["max_length_pair"])
            probs = probs.reshape(len(ranked), K)
            order = np.argsort(-probs, axis=1, kind="stable")      # 同分保持第一阶段顺序
            reranked = np.take_along_axis(ranked, order, 1)
            metrics, ranks = evaluate_ranking(task, reranked, ks)
            report["rerank"].setdefault(method, {})[name] = {
                **metrics, "pairs_scored": len(pairs), "seconds": round(seconds, 2),
                "pairs_per_second": len(pairs) / seconds,
                # 饱和诊断：候选中 P(同义)≥0.99 的比例、每个查询平均有几个这样的候选
                "share_p_ge_0.99": float((probs >= 0.99).mean()),
                "mean_candidates_p_ge_0.99": float((probs >= 0.99).sum(1).mean()),
                "unique_score_share": float(np.mean([len(np.unique(row)) / K for row in probs]))}
            # 精排深度：只重排第一阶段前 d 个（其余保持原序），成本与 d 成正比
            for depth in rcfg["rerank_depths"]:
                head = np.take_along_axis(ranked[:, :depth], np.argsort(-probs[:, :depth], axis=1,
                                                                        kind="stable"), 1)
                depth_metrics, _ = evaluate_ranking(task, np.concatenate([head, ranked[:, depth:]], 1), ks)
                report["rerank_depth"].setdefault(method, {}).setdefault(name, {})[str(depth)] = {
                    **depth_metrics, "pairs_scored": depth * len(ranked)}
            if name == "test":
                test_ranks[f"{first}+{method}"] = ranks
            print(f"{first} → {method}", name, metrics, flush=True)
        del model
        torch.cuda.empty_cache()

    test = report["setup"]["test"]
    report["full_cross_estimate"] = {
        method: {"pairs": test["queries"] * (test["corpus"] - 1),
                 "estimated_seconds": test["queries"] * (test["corpus"] - 1)
                 / report["rerank"][method]["test"]["pairs_per_second"]}
        for method in cross_methods}
    report["test_first_relevant_rank"] = test_ranks
    write_json(ROOT / "results" / "retrieval.json", report)


if __name__ == "__main__":
    main()
