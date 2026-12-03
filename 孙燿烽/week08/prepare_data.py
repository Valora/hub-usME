"""LCQMC parquet → data/{train,val,test}.jsonl，并做数据审计（结果写入 data/manifest.json）。

切分沿用官方 train / validation / test（LCQMC 的 test 有公开标签，可直接作最终评测）。
只清洗训练集，验证集和测试集保持官方原样：
  1. 训练集中与验证/测试集**同一句对**（不分先后顺序）的样本删除 —— 防止句对级泄漏；
  2. 训练集内部完全重复的句对只保留一条；同一句对标签互相矛盾的全部删除。
单句在不同集合里重复出现是 LCQMC 的正常现象（同一问题与不同句子配对），保留并统计。
"""

from collections import Counter, defaultdict

import numpy as np

from common import ROOT, config, file_sha256, write_json, write_jsonl


def read_parquet(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def to_rows(raw, prefix):
    rows = []
    for i, r in enumerate(raw):
        s1, s2 = r["sentence1"].strip(), r["sentence2"].strip()
        if not s1 or not s2:
            raise ValueError(f"{prefix}-{i}: 空句子")
        label = int(r["score"])
        if label not in (0, 1):
            raise ValueError(f"{prefix}-{i}: 非法标签 {label}")
        rows.append({"id": f"{prefix}-{i:06d}", "sentence1": s1, "sentence2": s2, "label": label})
    return rows


def key(r):
    return tuple(sorted((r["sentence1"], r["sentence2"])))


def clean_train(train, held_out):
    held = {key(r) for r in held_out}
    labels = defaultdict(set)
    for r in train:
        labels[key(r)].add(r["label"])
    kept, seen = [], set()
    stats = Counter()
    for r in train:
        k = key(r)
        if k in held:
            stats["overlap_with_val_or_test"] += 1
        elif len(labels[k]) > 1:
            stats["conflicting_label_duplicates"] += 1
        elif k in seen:
            stats["exact_duplicates"] += 1
        else:
            seen.add(k)
            kept.append(r)
    return kept, dict(stats)


def describe(rows):
    lengths = np.array([len(r["sentence1"]) for r in rows] + [len(r["sentence2"]) for r in rows])
    pos = sum(r["label"] for r in rows)
    return {
        "pairs": len(rows), "positive": pos, "negative": len(rows) - pos,
        "positive_rate": round(pos / len(rows), 4),
        "unique_sentences": len({r["sentence1"] for r in rows} | {r["sentence2"] for r in rows}),
        "chars_mean": round(float(lengths.mean()), 2),
        "chars_p95": int(np.percentile(lengths, 95)), "chars_max": int(lengths.max()),
        "identical_pairs": sum(r["sentence1"] == r["sentence2"] for r in rows),
    }


LENGTH_BINS = [(0, 8), (8, 10), (10, 13), (13, None)]


def label_rate_by_length(rows):
    """按句对中「较短一句」的字数分桶的正例率。官方验证集较短句 <10 字的句对全部是负例，测试集不是，
    这会让依赖长度的分数在验证集上选出的阈值迁移到测试集时偏移（README 第 3 节）。"""
    out = {}
    for lo, hi in LENGTH_BINS:
        labels = [r["label"] for r in rows
                  if lo <= min(len(r["sentence1"]), len(r["sentence2"])) < (hi or 10 ** 9)]
        out[f"[{lo},{hi or ''})"] = {"pairs": len(labels),
                                     "positive_rate": round(float(np.mean(labels)), 4) if labels else None}
    return out


def char_jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def main():
    cfg = config()
    src = ROOT / ".cache" / "lcqmc"
    raw = {name: read_parquet(src / path) for name, path in cfg["dataset"]["files"].items()}
    train = to_rows(raw["train"], "train")
    val = to_rows(raw["validation"], "val")
    test = to_rows(raw["test"], "test")
    train_clean, removed = clean_train(train, val + test)

    splits = {"train": train_clean, "val": val, "test": test}
    for name, rows in splits.items():
        write_jsonl(ROOT / "data" / f"{name}.jsonl", rows)

    sentences = {n: {r["sentence1"] for r in rows} | {r["sentence2"] for r in rows}
                 for n, rows in splits.items()}
    pairs = {n: {key(r) for r in rows} for n, rows in splits.items()}
    # 词面重叠是 LCQMC 的难点：负例也大多是「字面很像」的句对（见 README 数据一节）
    lexical = {}
    for name in ("val", "test"):
        rows = splits[name]
        for label in (0, 1):
            vals = [char_jaccard(r["sentence1"], r["sentence2"]) for r in rows if r["label"] == label]
            lexical[f"{name}_label{label}_char_jaccard_mean"] = round(float(np.mean(vals)), 4)
    manifest = {
        "source": {"repo_id": cfg["dataset"]["repo_id"], "revision": cfg["dataset"]["revision"]},
        "raw_train_pairs": len(train),
        "train_removed": removed,
        "splits": {n: describe(rows) for n, rows in splits.items()},
        "pair_overlap_after_cleaning": {
            "train_val": len(pairs["train"] & pairs["val"]),
            "train_test": len(pairs["train"] & pairs["test"]),
            "val_test": len(pairs["val"] & pairs["test"]),
        },
        "sentence_overlap": {
            "val_sentences_seen_in_train": round(len(sentences["val"] & sentences["train"])
                                                 / len(sentences["val"]), 4),
            "test_sentences_seen_in_train": round(len(sentences["test"] & sentences["train"])
                                                  / len(sentences["test"]), 4),
        },
        "lexical_overlap": lexical,
        "positive_rate_by_shorter_sentence_chars": {n: label_rate_by_length(rows) for n, rows in splits.items()},
        "files_sha256": {f"{n}.jsonl": file_sha256(ROOT / "data" / f"{n}.jsonl") for n in splits},
    }
    write_json(ROOT / "data" / "manifest.json", manifest)
    print(f"train {len(train)} → {len(train_clean)} (removed {removed})")
    for n, rows in splits.items():
        print(n, describe(rows))
    print(manifest["pair_overlap_after_cleaning"], manifest["sentence_overlap"], lexical)


if __name__ == "__main__":
    main()
