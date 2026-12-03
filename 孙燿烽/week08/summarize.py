"""汇总：核对每份结果 → 主表 / 基模对照 / 层数与损失对照 / 配对 bootstrap / 词面重叠分桶 / 错例 / 检索 / 图。

核对内容：结果文件对应的 val/test 与当前 data/ 一致；用保存的分数和阈值重算指标与文件一致；
「val_search」方法的阈值确实等于只用验证集搜出来的阈值（不偷看测试集）。
"""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (BASE_NAMES, ROOT, config, fingerprint, load_split, method_name, pair_metrics, read_json,
                    search_threshold, write_json)

BASES = ["bert", "roberta", "macbert", "bge"]
LEXICAL = ["lexical_jaccard", "lexical_bm25"]
ZERO_SHOT = [f"bi_zs_{b}" for b in BASES]
BI = [f"bi_cosine_{b}" for b in BASES]
CROSS = [f"cross_{b}" for b in BASES]
LAYERS = ["bi_cosine_bert", "bi_cosine_bert_l4", "cross_bert", "cross_bert_l4"]
LOSSES = ["bi_cosine_bert", "bi_cosent_bert", "bi_infonce_bert", "bi_triplet_bert"]
LOSSES_BGE = ["bi_cosine_bge", "bi_cosent_bge", "bi_infonce_bge"]
ORDER = (LEXICAL + ZERO_SHOT + BI + CROSS + ["bi_cosine_bert_l4", "cross_bert_l4"] + LOSSES[1:]
         + LOSSES_BGE[1:])
SHORT_BASE = {"bert": "BERT", "roberta": "RoBERTa-wwm", "macbert": "MacBERT", "bge": "bge-small"}
JACCARD_BINS = [(0.0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]


def short(method):
    if method.endswith("@val_thr"):
        return short(method.removesuffix("@val_thr")) + " @val-thr"
    if method == "lexical_jaccard":
        return "Char Jaccard"
    if method == "lexical_bm25":
        return "BM25"
    kind, *rest = method.split("_")
    suffix = " (4L)" if rest[-1] == "l4" else ""
    if kind == "bi":
        loss, base = rest[0], rest[1]
        if loss == "zs":
            return f"Zero-shot {SHORT_BASE[base]}"
        return f"Bi-{loss} {SHORT_BASE[base]}{suffix}"
    return f"Cross {SHORT_BASE[rest[0]]}{suffix}"


def validate(result, splits):
    for name in ("val", "test"):
        if result["split_sha256"][name] != fingerprint(splits[name]):
            raise ValueError(f"{result['method']}: {name} 与当前 data/ 不一致，需要重跑")
        labels = [r["label"] for r in splits[name]]
        recomputed = pair_metrics(labels, result[f"{name}_scores"], result["threshold"])
        for key, value in recomputed.items():
            if abs(value - result["metrics"][name][key]) > 1e-9:
                raise ValueError(f"{result['method']}: {name} {key} 重算不一致")
    if result["decision"] == "val_search":
        threshold, _ = search_threshold(result["val_scores"], [r["label"] for r in splits["val"]])
        if abs(threshold - result["threshold"]) > 1e-9:
            raise ValueError(f"{result['method']}: 阈值不是在验证集上搜出的")
    elif result["threshold"] != 0.5:
        raise ValueError(f"{result['method']}: argmax 方法的阈值应为 0.5")


def correct_matrix(results, methods, test):
    labels = np.array([r["label"] for r in test])
    return {m: ((np.array(results[m]["test_scores"]) >= results[m]["threshold"]).astype(int) == labels)
            for m in methods}


def paired_bootstrap(correct, pairs, repetitions, seed):
    n = len(next(iter(correct.values())))
    idx = np.random.default_rng(seed).integers(0, n, size=(repetitions, n), dtype=np.int32)
    out = []
    for a, b in pairs:
        if a not in correct or b not in correct:
            continue
        diff = correct[a].astype(float) - correct[b].astype(float)
        boots = diff[idx].mean(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out.append({"a": a, "b": b, "diff_acc": float(diff.mean()), "ci95": [float(lo), float(hi)],
                    "a_only_correct": int(((diff > 0)).sum()), "b_only_correct": int((diff < 0).sum())})
    return out


def fmt(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}"


def row(result):
    t, v, c = result["metrics"]["test"], result["metrics"]["val"], result["cost"]
    sel = result.get("selected") or {}
    tuned = result["extra"].get("val_tuned")
    return {
        "method": result["method"], "name": result["name"], "decision": result["decision"],
        "threshold": result["threshold"], "val_acc": v["accuracy"],
        "test_acc": t["accuracy"], "test_f1_weighted": t["f1_weighted"], "test_f1_pos": t["f1_pos"],
        "test_precision_pos": t["precision_pos"], "test_recall_pos": t["recall_pos"], "test_auc": t["auc"],
        "test_pred_pos_rate": t["predicted_pos_rate"],
        "test_acc_val_tuned": tuned["test"]["accuracy"] if tuned else None,
        "val_tuned_threshold": tuned["threshold"] if tuned else None,
        "selected_epoch": sel.get("epoch"), "train_seconds": c.get("train_seconds", 0.0),
        "ms_per_pair": c.get("ms_per_pair"), "peak_gpu_gib": c.get("peak_gpu_gib", 0.0),
        "params_m": c.get("params", 0) / 1e6,
    }


def threshold_transfer(results, methods, test):
    """诊断（不参与任何选择）：把「排序能力」和「阈值从 val 迁移到 test」两种损失拆开。

    test_oracle_acc 用测试集标签搜阈值，是偷看测试集的上限，只用来回答
    「这个方法掉分是因为分不开，还是因为验证集上选的切点在测试集上不合适」。
    """
    labels = [r["label"] for r in test]
    out = []
    for m in methods:
        r = results[m]
        oracle_thr, _ = search_threshold(r["test_scores"], labels)
        oracle = pair_metrics(labels, r["test_scores"], oracle_thr)
        out.append({"method": m, "threshold": r["threshold"], "test_oracle_threshold": oracle_thr,
                    "test_acc": r["metrics"]["test"]["accuracy"], "test_oracle_acc": oracle["accuracy"],
                    "test_pred_pos_rate": r["metrics"]["test"]["predicted_pos_rate"],
                    "val_auc": r["metrics"]["val"]["auc"], "test_auc": r["metrics"]["test"]["auc"]})
    return out


LENGTH_DIAGNOSTIC = ["bi_cosine_bert", "bi_cosent_bert", "cross_bert"]


def length_diagnostic(results, val, test):
    """诊断（偷看测试集，不参与任何选择）：按「较短一句」字数分桶，分别在 val / test 上搜最优阈值。
    若同一桶内两个集合的最优阈值接近、而桶间差很大，阈值偏移就来自两个集合的长度构成不同。"""
    from prepare_data import LENGTH_BINS
    out = []
    for lo, hi in LENGTH_BINS:
        row = {"bin": f"[{lo},{hi or ''})"}
        for name, rows in (("val", val), ("test", test)):
            mask = np.array([lo <= min(len(r["sentence1"]), len(r["sentence2"])) < (hi or 10 ** 9)
                             for r in rows])
            labels = np.array([r["label"] for r in rows])[mask]
            row[f"{name}_pairs"], row[f"{name}_pos_rate"] = int(mask.sum()), float(labels.mean())
            for m in LENGTH_DIAGNOSTIC:
                if m in results:
                    scores = np.array(results[m][f"{name}_scores"])[mask]
                    single = labels.min() == labels.max()
                    row[f"{m}_{name}_opt_thr"] = None if single else search_threshold(scores, labels)[0]
        out.append(row)
    return out


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" if i == 0 else "---:"
                                                              for i in range(len(headers))) + "|"]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def jaccard(r):
    a, b = set(r["sentence1"]), set(r["sentence2"])
    return len(a & b) / len(a | b)


def by_overlap(results, methods, test, correct):
    jac = np.array([jaccard(r) for r in test])
    labels = np.array([r["label"] for r in test])
    table = []
    for lo, hi in JACCARD_BINS:
        mask = (jac >= lo) & (jac < hi)
        entry = {"bin": f"[{lo:.1f}, {min(hi, 1.0):.1f}{']' if hi > 1 else ')'}", "n": int(mask.sum()),
                 "positive_rate": float(labels[mask].mean())}
        for m in methods:
            if m in correct:
                entry[m] = float(correct[m][mask].mean())
        table.append(entry)
    return table


def error_examples(results, method, test, k=12):
    scores = np.array(results[method]["test_scores"])
    thr = results[method]["threshold"]
    labels = np.array([r["label"] for r in test])
    preds = (scores >= thr).astype(int)
    out = {}
    for kind, mask, key in [("false_positive", (preds == 1) & (labels == 0), lambda i: -scores[i]),
                            ("false_negative", (preds == 0) & (labels == 1), lambda i: scores[i])]:
        idx = sorted(np.flatnonzero(mask), key=key)[:k]
        out[kind] = {"count": int(mask.sum()),
                     "most_confident": [{**test[i], "score": float(scores[i]),
                                         "char_jaccard": round(jaccard(test[i]), 3)} for i in idx]}
    return out


def plot_all(results, rows, overlap, retrieval):
    out = ROOT / "results"
    # 1) 全部方法测试集 Acc
    methods = [m for m in ORDER if m in results]
    colors = {"lexical": "#8c8c8c", "bi_zs": "#9ecae9", "bi": "#4c78a8", "cross": "#f58518"}
    def color(m):
        return colors["lexical"] if m.startswith("lexical") else colors["bi_zs"] if m.startswith("bi_zs") \
            else colors["cross"] if m.startswith("cross") else colors["bi"]
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(methods) + 1.4))
    y = np.arange(len(methods))[::-1]
    vals = [results[m]["metrics"]["test"]["accuracy"] for m in methods]
    ax.barh(y, vals, color=[color(m) for m in methods])
    ax.set_yticks(y, [short(m) for m in methods])
    ax.set_xlim(0.5, 0.95)
    ax.set_xlabel("LCQMC test accuracy (n=12,500; threshold from val, Cross = argmax)")
    for yi, v in zip(y, vals):
        ax.text(v + 0.003, yi, f"{v:.4f}", va="center", fontsize=8)
    ax.set_title("All methods")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)

    # 2) 基模 × 范式
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(BASES))
    for i, (prefix, label, c) in enumerate([("bi_zs_", "Zero-shot vectors", colors["bi_zs"]),
                                            ("bi_cosine_", "BiEncoder (cosine loss)", colors["bi"]),
                                            ("cross_", "CrossEncoder", colors["cross"])]):
        vals = [results.get(prefix + b, {}).get("metrics", {}).get("test", {}).get("accuracy", np.nan)
                for b in BASES]
        ax.bar(x + (i - 1) * 0.27, vals, 0.27, label=label, color=c)
        for xi, v in zip(x, vals):
            if not np.isnan(v):
                ax.text(xi + (i - 1) * 0.27, v + 0.004, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, [SHORT_BASE[b] for b in BASES])
    ax.set_ylim(0.65, 0.92)
    ax.set_ylabel("test accuracy")
    ax.set_title("Base model x paradigm (LCQMC test)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "base_models.png", dpi=150)
    plt.close(fig)

    # 3) 分数分布（测试集，正/负例）
    picks = [m for m in ["bi_zs_bge", "bi_cosine_macbert", "bi_cosent_bert", "cross_macbert"] if m in results]
    if picks:
        test_labels = np.array([r["label"] for r in load_split("test")])
        fig, axes = plt.subplots(1, len(picks), figsize=(4 * len(picks), 3.3))
        for ax, m in zip(np.atleast_1d(axes), picks):
            s = np.array(results[m]["test_scores"])
            ax.hist(s[test_labels == 1], bins=60, alpha=0.6, density=True, label="similar (1)", color="#4c78a8")
            ax.hist(s[test_labels == 0], bins=60, alpha=0.6, density=True, label="different (0)", color="#e45756")
            ax.axvline(results[m]["threshold"], color="black", ls="--", lw=1)
            ax.set_title(short(m), fontsize=10)
            ax.set_xlabel("P(match)" if m.startswith("cross") else "cosine similarity")
        np.atleast_1d(axes)[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "score_distributions.png", dpi=150)
        plt.close(fig)

    # 4) 训练曲线：左 = 损失消融的训练 loss；中 = 各基模 Bi-cosine（虚线）与 Cross（实线）；右 = 损失消融的验证曲线
    base_colors = {"bert": "#4c78a8", "roberta": "#e45756", "macbert": "#54a24b", "bge": "#b279a2"}
    loss_colors = {"cosine": "#4c78a8", "cosent": "#f58518", "infonce": "#54a24b", "triplet": "#e45756"}
    trained = [m for m in ORDER if m in results and results[m]["extra"].get("loss_curve")]
    if trained:
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
        def curve(ax, m, **style):
            hist = results[m]["history"]
            ax.plot([h["epoch"] for h in hist], [h["select_value"] for h in hist], marker="o", ms=4,
                    label=short(m), **style)
        for m in [x for x in dict.fromkeys(BI + CROSS + LAYERS) if x in results]:
            base = m.split("_")[2] if m.startswith("bi_") else m.split("_")[1]
            curve(axes[1], m, color=base_colors[base], ls="-" if m.startswith("cross") else "--",
                  alpha=0.55 if m.endswith("_l4") else 1.0, lw=1 if m.endswith("_l4") else 1.6)
        for m in [x for x in LOSSES + LOSSES_BGE if x in results]:
            curve(axes[2], m, color=loss_colors[m.split("_")[1]], ls="--" if m.endswith("_bge") else "-")
        for m in [x for x in LOSSES if x in results]:
            pts = results[m]["extra"]["loss_curve"]
            steps = np.array([c["step"] for c in pts]) / results[m]["cost"]["total_steps"] * 2
            axes[0].plot(steps, np.array([c["loss"] for c in pts]) / pts[0]["loss"], label=short(m), lw=1,
                         color=loss_colors[m.split("_")[1]])
        axes[0].set_xlabel("epoch")
        axes[0].set_ylabel("train loss / first logged loss")
        axes[0].set_title("Loss ablation (bert-base): training loss")
        axes[1].set_title("Base models: Bi-cosine (dashed) vs Cross (solid)")
        axes[2].set_title("Loss ablation: bert-base (solid), bge-small (dashed)")
        for ax in axes[1:]:
            ax.set_xlabel("epoch")
            ax.set_ylabel("val weighted F1 (selection metric)")
        for ax in axes:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "training_curves.png", dpi=150)
        plt.close(fig)

    # 5) 词面重叠分桶
    methods = [m for m in ["lexical_jaccard", "bi_zs_bge", "bi_cosine_bert", "bi_cosent_bert", "cross_bert"]
               if m in results]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(overlap))
    width = 0.8 / max(len(methods), 1)
    for i, m in enumerate(methods):
        ax.bar(x + (i - (len(methods) - 1) / 2) * width, [b[m] for b in overlap], width, label=short(m))
    ax.set_xticks(x, [f"{b['bin']}\nn={b['n']}, pos={b['positive_rate']:.0%}" for b in overlap], fontsize=8)
    ax.set_xlabel("character Jaccard between the two sentences")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=8)
    ax.set_title("Accuracy by lexical overlap")
    fig.tight_layout()
    fig.savefig(out / "overlap_bins.png", dpi=150)
    plt.close(fig)

    # 6) 检索：左 = Hit@k；右 = 精排深度（只重排第一阶段前 d 个）对 MRR@10 的影响
    if retrieval:
        ks = config()["retrieval"]["ks"]
        first = retrieval["selected_first_stage"]
        best_bi = max((m for m in retrieval["first_stage"] if m.startswith("bi_") and not m.startswith("bi_zs")),
                      key=lambda m: (retrieval["first_stage"][m]["val"]["mrr@10"], m))
        lines = [("BM25", retrieval["first_stage"]["lexical_bm25"]["test"], "#8c8c8c", "-")]
        for m in dict.fromkeys([first, best_bi]):
            lines.append((f"{short(m)} (first stage)", retrieval["first_stage"][m]["test"],
                          "#4c78a8" if m == first else "#54a24b", "-"))
        if retrieval["rerank"]:
            best_cross = max(retrieval["rerank"], key=lambda m: (retrieval["rerank"][m]["val"]["mrr@10"], m))
            lines.append((f"{short(first)} -> {short(best_cross)}", retrieval["rerank"][best_cross]["test"],
                          "#f58518", "--"))
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
        for label, metrics, c, ls in lines:
            axes[0].plot(ks, [metrics[f"hit@{k}"] for k in ks], marker="o", label=label, color=c, ls=ls)
        axes[0].set_xscale("log")
        axes[0].set_xticks(ks, [str(k) for k in ks])
        axes[0].set_xlabel("k")
        axes[0].set_ylabel("Hit@k (test)")
        axes[0].set_title(f"Retrieval over {retrieval['setup']['test']['corpus']:,} test sentences")
        axes[0].legend(fontsize=8)
        depths = config()["retrieval"]["rerank_depths"]
        base_line = retrieval["first_stage"][first]["test"]["mrr@10"]
        axes[1].axhline(base_line, color="#4c78a8", ls=":", label=f"{short(first)} alone")
        for m in retrieval.get("rerank_depth", {}):
            d = retrieval["rerank_depth"][m]["test"]
            axes[1].plot(depths, [d[str(k)]["mrr@10"] for k in depths], marker="o", label=f"rerank by {short(m)}")
        axes[1].set_xscale("log")
        axes[1].set_xticks(depths, [str(k) for k in depths])
        axes[1].set_xlabel("rerank depth d (top-d of first stage re-scored)")
        axes[1].set_ylabel("MRR@10 (test)")
        axes[1].set_title("Rerank depth")
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "retrieval.png", dpi=150)
        plt.close(fig)


def main():
    cfg = config()
    splits = {name: load_split(name) for name in ("val", "test")}
    test = splits["test"]
    results = {}
    for path in sorted((ROOT / "results").glob("*.json")):
        if path.stem.startswith(("bi_", "cross_", "lexical_")):
            result = read_json(path)
            validate(result, splits)
            results[path.stem] = result
    print(f"validated {len(results)} result files", flush=True)
    methods = [m for m in ORDER if m in results]
    rows = [row(results[m]) for m in methods]
    correct = correct_matrix(results, methods, test)
    labels = np.array([r["label"] for r in test])
    for m in methods:   # CrossEncoder 另一口径：验证集重搜的阈值（仍只用验证集），供配对比较
        tuned = results[m]["extra"].get("val_tuned")
        if tuned:
            correct[f"{m}@val_thr"] = (np.array(results[m]["test_scores"]) >= tuned["threshold"]) == labels

    comparisons = [(f"bi_cosine_{b}", f"bi_zs_{b}") for b in BASES]
    comparisons += [(f"cross_{b}", f"bi_cosine_{b}") for b in BASES]
    comparisons += [(f"{k}_{b}", f"{k}_bert") for k in ("bi_cosine", "cross") for b in BASES[1:]]
    comparisons += [("bi_cosine_bert", "bi_cosine_bert_l4"), ("cross_bert", "cross_bert_l4")]
    comparisons += [(m, "bi_cosine_bert") for m in LOSSES[1:]]
    comparisons += [(m, "bi_zs_bge") for m in LOSSES_BGE]
    comparisons += [("bi_cosent_bge", "bi_cosent_bert"), ("bi_infonce_bge", "bi_infonce_bert")]
    comparisons += [("bi_cosent_bert", "cross_bert"), ("cross_bert@val_thr", "cross_bert"),
                    ("cross_bert@val_thr", "bi_cosent_bert")]
    comparisons += [("bi_zs_bge", "lexical_jaccard")]
    comparisons = list(dict.fromkeys(comparisons))
    boot = paired_bootstrap(correct, comparisons, cfg["bootstrap"]["repetitions"], cfg["seed"])
    write_json(ROOT / "results" / "paired_bootstrap.json", boot)

    overlap = by_overlap(results, methods, test, correct)
    trained_bi = [m for m in methods if m.startswith("bi_") and not m.startswith("bi_zs")]
    cross = [m for m in methods if m.startswith("cross_")]
    errors = {}
    best = {}
    for group, cands in [("best_bi", trained_bi), ("best_cross", cross)]:
        if cands:
            best[group] = max(cands, key=lambda m: (results[m]["metrics"]["val"]["accuracy"], m))
            errors[best[group]] = error_examples(results, best[group], test)
    if len(best) == 2:
        b, c = correct[best["best_bi"]], correct[best["best_cross"]]
        errors["agreement"] = {"methods": best, "both_correct": int((b & c).sum()),
                               "bi_only": int((b & ~c).sum()), "cross_only": int((~b & c).sum()),
                               "both_wrong": int((~b & ~c).sum())}
    write_json(ROOT / "results" / "errors.json", errors)

    retrieval_path = ROOT / "results" / "retrieval.json"
    retrieval = read_json(retrieval_path) if retrieval_path.exists() else None

    transfer = threshold_transfer(results, methods, test)
    length_diag = length_diagnostic(results, splits["val"], test)
    write_json(ROOT / "results" / "summary.json", {"rows": rows, "overlap_bins": overlap, "best": best,
                                                    "threshold_transfer_diagnostic": transfer,
                                                    "length_threshold_diagnostic": length_diag})
    with (ROOT / "results" / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    md = ["# 汇总表（由 summarize.py 生成）", "",
          "测试集 = LCQMC 官方 test（12,500 对，正例 50%）。BiEncoder / 词面方法的阈值在验证集上搜索；"
          "CrossEncoder 主口径为 argmax（P≥0.5），另列验证集重搜阈值的结果。", "",
          "## 全部方法", ""]
    md.append(md_table(
        ["方法", "Acc", "F1(w)", "F1(正例)", "P(正例)", "R(正例)", "AUC", "阈值", "val Acc", "选中 epoch",
         "训练秒", "ms/对", "显存 GiB", "参数 M"],
        [[r["name"], fmt(r["test_acc"]), fmt(r["test_f1_weighted"]), fmt(r["test_f1_pos"]),
          fmt(r["test_precision_pos"]), fmt(r["test_recall_pos"]), fmt(r["test_auc"]), fmt(r["threshold"], 3),
          fmt(r["val_acc"]), r["selected_epoch"] or "—", f"{r['train_seconds']:.0f}",
          fmt(r["ms_per_pair"], 3), fmt(r["peak_gpu_gib"], 2), f"{r['params_m']:.1f}"] for r in rows]))
    cross_rows = [r for r in rows if r["test_acc_val_tuned"] is not None]
    if cross_rows:
        md += ["", "## CrossEncoder：argmax vs 验证集重搜阈值", ""]
        md.append(md_table(["方法", "argmax Acc", "预测正例率", "重搜阈值", "重搜后 Acc"],
                           [[r["name"], fmt(r["test_acc"]), fmt(r["test_pred_pos_rate"], 3),
                             fmt(r["val_tuned_threshold"], 3), fmt(r["test_acc_val_tuned"])] for r in cross_rows]))
    md += ["", "## 阈值迁移诊断（仅用于解释，不参与任何选择）", "",
           "「测试集最优阈值 Acc」偷看了测试集标签，是上限；它与实际 Acc 的差距 = 验证集阈值迁移到测试集的损失，"
           "AUC 则与阈值无关，只反映排序能力。", ""]
    md.append(md_table(["方法", "实际阈值", "测试集最优阈值", "实际 Acc", "测试集最优阈值 Acc", "差距",
                        "预测正例率", "val AUC", "test AUC"],
                       [[short(x["method"]), fmt(x["threshold"], 3), fmt(x["test_oracle_threshold"], 3),
                         fmt(x["test_acc"]), fmt(x["test_oracle_acc"]),
                         f"{(x['test_oracle_acc'] - x['test_acc']) * 100:.2f}",
                         fmt(x["test_pred_pos_rate"], 3), fmt(x["val_auc"]), fmt(x["test_auc"])]
                        for x in transfer]))
    diag_methods = [m for m in LENGTH_DIAGNOSTIC if m in results]
    md += ["", "## 按较短句字数分桶的最优阈值（诊断，偷看测试集，不参与任何选择）", "",
           "验证集中较短句 <10 字的句对全部是负例（单一类别，无法搜阈值，记「全负」），测试集同长度段正例约一半。", ""]
    thr = lambda v: "全负" if v is None else fmt(v, 3)
    md.append(md_table(
        ["较短句字数", "val 对数", "val 正例率", "test 对数", "test 正例率"]
        + [f"{short(m)} val/test 最优阈值" for m in diag_methods],
        [[d["bin"], d["val_pairs"], fmt(d["val_pos_rate"], 3), d["test_pairs"], fmt(d["test_pos_rate"], 3)]
         + [f"{thr(d[f'{m}_val_opt_thr'])} / {thr(d[f'{m}_test_opt_thr'])}" for m in diag_methods]
         for d in length_diag]))
    md += ["", "## 配对 bootstrap（测试集 Acc 差值 a − b，按句对重采样 "
           f"{cfg['bootstrap']['repetitions']} 次，95% 区间）", ""]
    md.append(md_table(["a", "b", "ΔAcc", "95% 区间", "仅 a 对", "仅 b 对"],
                       [[short(x["a"]), short(x["b"]), f"{x['diff_acc'] * 100:+.2f}",
                         f"[{x['ci95'][0] * 100:+.2f}, {x['ci95'][1] * 100:+.2f}]",
                         x["a_only_correct"], x["b_only_correct"]] for x in boot]))
    md += ["", "## 按两句字符 Jaccard 分桶的测试集 Acc", ""]
    bucket_methods = [m for m in methods if m in ("lexical_jaccard", "bi_zs_bge") or m in BI or m in CROSS or m in ("bi_cosent_bert", "bi_cosent_bge")]
    md.append(md_table(["Jaccard", "n", "正例率"] + [short(m) for m in bucket_methods],
                       [[b["bin"], b["n"], fmt(b["positive_rate"], 3)] + [fmt(b[m]) for m in bucket_methods]
                        for b in overlap]))
    if retrieval:
        ks = cfg["retrieval"]["ks"]
        s = retrieval["setup"]["test"]
        md += ["", f"## 检索（test：{s['corpus']:,} 句文档库，{s['queries']:,} 个查询）", ""]
        rrows = [[short(m), *[fmt(v["test"][f"hit@{k}"]) for k in ks], fmt(v["test"]["mrr@10"]),
                  fmt(v["val"]["mrr@10"])] for m, v in retrieval["first_stage"].items()]
        first = retrieval["selected_first_stage"]
        rrows += [[f"{short(first)} → {short(m)}", *[fmt(v["test"][f"hit@{k}"]) for k in ks],
                   fmt(v["test"]["mrr@10"]), fmt(v["val"]["mrr@10"])] for m, v in retrieval["rerank"].items()]
        md.append(md_table(["方法", *[f"Hit@{k}" for k in ks], "MRR@10", "val MRR@10"], rrows))
        depths = cfg["retrieval"]["rerank_depths"]
        md += ["", f"### 精排深度：只重排 {short(first)} 的前 d 个候选（test，Hit@1 / MRR@10）", ""]
        drows = [[short(first) + "（不精排）", *[f"{fmt(retrieval['first_stage'][first]['test']['hit@1'])} / "
                                               f"{fmt(retrieval['first_stage'][first]['test']['mrr@10'])}"
                                               for _ in depths]]]
        drows += [[short(m), *[f"{fmt(v['test'][str(d)]['hit@1'])} / {fmt(v['test'][str(d)]['mrr@10'])}"
                               for d in depths]] for m, v in retrieval.get("rerank_depth", {}).items()]
        md.append(md_table(["精排模型", *[f"d={d}（{d * s['queries']:,} 对）" for d in depths]], drows))
    (ROOT / "results" / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    plot_all(results, rows, overlap, retrieval)
    print("\n".join(md[:8 + len(rows)]))


if __name__ == "__main__":
    main()
