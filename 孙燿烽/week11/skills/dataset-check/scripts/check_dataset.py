"""检查文本数据集的质量，只读不写，只用标准库。

  python check_dataset.py train.jsonl test.jsonl
  python check_dataset.py data.csv --text content --label category
  python check_dataset.py pairs.jsonl --text sentence1,sentence2

问题代号与 references/fix-guide.md 的小节一一对应。
"""

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

TEXT_CANDIDATES = [("text",), ("sentence1", "sentence2"), ("sentence",), ("content",), ("review",), ("question",)]
LABEL_CANDIDATES = ["label", "labels", "category", "class", "lang"]
IMBALANCE_RATIO = 5     # 最大类 / 最小类达到这个倍数就提示
MAX_EXAMPLES = 3


def read_rows(path):
    """返回 [(行号, dict 或 None)]，None 表示这一行解析不了。"""
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            # 列数对不上时，DictReader 把多出的值放在 None 键下、缺的值填 None
            return [(reader.line_num, None if None in row or None in row.values() else row) for row in reader]
    if path.suffix != ".jsonl":
        raise SystemExit(f"错误：不支持 {path.name}，只能检查 .jsonl 和 .csv 文件")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = None
        rows.append((number, row if isinstance(row, dict) else None))
    return rows


def pick_columns(name, rows, text_arg, label_arg):
    columns = list(dict.fromkeys(k for _, row in rows if row for k in row))
    if text_arg:
        text = tuple(c.strip() for c in text_arg.split(","))
    else:
        text = next((c for c in TEXT_CANDIDATES if set(c) <= set(columns)), None)
    label = label_arg or next((c for c in LABEL_CANDIDATES if c in columns), None)
    missing = [c for c in (*(text or ()), *([label] if label else [])) if c not in columns]
    if not text or missing:
        reason = f"没有 {'、'.join(missing)} 这一列" if missing else "认不出哪一列是文本"
        raise SystemExit(f"错误：{name} {reason}。现有的列：{'、'.join(columns) or '（无）'}。"
                         "请用 --text 和 --label 指定列名后重跑")
    return text, label


def blank(value):
    return value is None or not str(value).strip()


def lines_of(numbers):
    shown = "、".join(str(n) for n in numbers[:MAX_EXAMPLES])
    return f"第 {shown} 行" + (" 等" if len(numbers) > MAX_EXAMPLES else "")


def check_file(path, text_arg, label_arg):
    """返回 (报告文字, 问题列表, {文本: [(行号, 标签)]})。"""
    rows = read_rows(path)
    text_cols, label_col = pick_columns(path.name, rows, text_arg, label_arg)
    bad, empty, no_label, labels, lengths = [], [], [], Counter(), []
    groups = defaultdict(list)
    for number, row in rows:
        if row is None:
            bad.append(number)
            continue
        parts = [row.get(c) for c in text_cols]
        if any(blank(p) for p in parts):
            empty.append(number)
            continue
        text = "\t".join(" ".join(str(p).split()) for p in parts)   # 空白差异不算不同文本
        label = None
        if label_col:
            if blank(row.get(label_col)):
                no_label.append(number)
            else:
                label = str(row[label_col]).strip()
                labels[label] += 1
        lengths.append(len(text))
        groups[text].append((number, label))

    conflicts, extra = [], []
    for items in groups.values():
        if len({label for _, label in items if label is not None}) > 1:
            conflicts.append([number for number, _ in items])
        else:
            extra += [number for number, _ in items[1:]]

    problems = []
    for code, title, numbers in (("BAD_ROW", "解析不了的行", bad), ("EMPTY", "文本为空", empty),
                                 ("NO_LABEL", "缺少标签", no_label)):
        if numbers:
            problems.append(f"[{code}] {path.name}：{title} {len(numbers)} 行（{lines_of(numbers)}）")
    if conflicts:
        examples = "；".join("第 " + "、".join(map(str, c)) + " 行" for c in conflicts[:MAX_EXAMPLES])
        problems.append(f"[CONFLICT] {path.name}：同一文本有不同标签 {len(conflicts)} 组（{examples}）")
    if extra:
        problems.append(f"[DUPLICATE] {path.name}：重复的多余行 {len(extra)} 行（{lines_of(sorted(extra))}）")
    if len(labels) > 1:
        (big, most), (small, least) = labels.most_common()[0], labels.most_common()[-1]
        if most / least >= IMBALANCE_RATIO:
            problems.append(f"[IMBALANCE] {path.name}：最多的类 {big}（{most}）是最少的类 {small}（{least}）的 "
                            f"{most / least:.1f} 倍")

    report = [f"## {path.name}", f"- 行数：{len(rows)}，有效文本：{len(lengths)}",
              f"- 文本列：{'+'.join(text_cols)}；标签列：{label_col or '无（跳过标签相关检查）'}"]
    if labels:
        dist = "，".join(f"{k}={v}" for k, v in labels.most_common(12))
        report.append(f"- 标签分布（{len(labels)} 类）：{dist}" + ("，……" if len(labels) > 12 else ""))
    if lengths:
        report.append(f"- 文本长度（字符）：最短 {min(lengths)}，中位数 {statistics.median(lengths):g}，最长 {max(lengths)}")
    return "\n".join(report), problems, groups


def check_overlap(name_a, groups_a, name_b, groups_b):
    shared = [t for t in groups_a if t in groups_b]
    if not shared:
        return []
    differ = sum({x for _, x in groups_a[t]} != {x for _, x in groups_b[t]} for t in shared)
    examples = "；".join(f"{name_a} 第 {groups_a[t][0][0]} 行 = {name_b} 第 {groups_b[t][0][0]} 行"
                        for t in shared[:MAX_EXAMPLES])
    return [f"[LEAKAGE] {name_a} 与 {name_b}：相同文本 {len(shared)} 条，占 {name_b} 不同文本的 "
            f"{len(shared) / len(groups_b):.2%}" + (f"，其中 {differ} 条标签还不一致" if differ else "") + f"（{examples}）"]


def main():
    parser = argparse.ArgumentParser(description="检查文本数据集的质量")
    parser.add_argument("files", nargs="+", type=Path, help="jsonl 或 csv；训练集放在测试集前面")
    parser.add_argument("--text", help="文本列名，句子对用逗号分隔")
    parser.add_argument("--label", help="标签列名")
    args = parser.parse_args()

    reports, problems, seen = [], [], []
    for path in args.files:
        if not path.is_file():
            raise SystemExit(f"错误：找不到文件 {path}")
        try:
            report, found, groups = check_file(path, args.text, args.label)
        except UnicodeDecodeError:
            raise SystemExit(f"错误：{path.name} 不是 UTF-8 编码，请先转码") from None
        reports.append(report)
        problems += found
        seen.append((path.name, groups))
    for (name_a, groups_a), (name_b, groups_b) in combinations(seen, 2):
        problems += check_overlap(name_a, groups_a, name_b, groups_b)

    print("\n\n".join(reports))
    print("\n## 发现的问题")
    print("\n".join(problems) if problems else "无")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
