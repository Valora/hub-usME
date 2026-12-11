"""汇总 results/runs/*.json → results/summary.md、results/summary.json。run_eval.py 跑完会自动调用。"""

from common import config, read_json, resolve, write_json

LEVELS = ("L1", "L2", "L3", "L4")
CHECKS = ("tools", "args", "answer", "grounded")


def pct(a, b):
    return f"{a / b:.0%}" if b else "—"


def stats(records):
    js = [r["judgment"] for r in records]
    by_level = {lv: [j for j in js if j["level"] == lv] for lv in LEVELS}
    n_claims = sum(j["claims"] for j in js)
    n_missing = sum(len(j["ungrounded"]) for j in js)
    tool_cases = [j for j in js if j["level"] != "L4"]
    return {
        "n": len(js),
        "pass": sum(j["pass"] for j in js),
        "answer_pass": sum(j["answer_pass"] for j in js),
        "levels": {lv: [sum(j["pass"] for j in v), len(v)] for lv, v in by_level.items()},
        "answer_levels": {lv: [sum(j["answer_pass"] for j in v), len(v)] for lv, v in by_level.items()},
        "basic": [sum(j["pass"] for j in by_level["L1"] + by_level["L2"]), len(by_level["L1"] + by_level["L2"])],
        "reliable": [sum(j["pass"] for j in by_level["L3"] + by_level["L4"]),
                     len(by_level["L3"] + by_level["L4"])],
        "check_fail": {c: sum(not j["checks"][c] for j in js) for c in CHECKS},
        "claims": n_claims, "ungrounded": n_missing,
        "grounding_rate": (n_claims - n_missing) / n_claims if n_claims else None,
        "avg_steps_L1_L3": sum(j["steps"] for j in tool_cases) / len(tool_cases) if tool_cases else 0,
        "tool_errors": sum(j["tool_errors"] for j in js),
        "format_errors": sum(j["format_errors"] for j in js),
        "lenient_calls": sum(j["lenient_calls"] for j in js),
        "lenient_cases": sum(j["lenient_calls"] > 0 for j in js),
        "lenient_cases_passed": sum(j["lenient_calls"] > 0 and j["pass"] for j in js),
        "forced_summary": sum(j["forced_summary"] for j in js),
        "avg_seconds": sum(j["seconds"] for j in js) / len(js),
    }


def summarize():
    cfg = config()
    suite = read_json(resolve(cfg["eval"]["cases"]))
    runs = []
    for run in cfg["eval"]["runs"]:
        path = resolve(f"results/runs/{run['name']}.json")
        if path.exists():
            runs.append(read_json(path))
    if not runs:
        print("results/runs/ 下没有结果")
        return
    table = {r["run"]["name"]: stats(r["records"]) for r in runs}
    names = list(table)

    md = ["# 工具调用评测汇总（由 summarize.py 生成）", "",
          f"评测集 data/cases.json，{len(suite['cases'])} 题，每级 8 题；max_steps = {runs[0]['max_steps']}；"
          "贪心解码，失败由注入制造，重跑结果一致。", "",
          "## 总表", "",
          "| 配置 | 模型 | 工具 | **通过** | L1 单工具 | L2 多步 | L3 失败恢复 | L4 边界 | 基础分 L1+L2 | 可靠分 L3+L4 "
          "| 只看答案 | 溯源率 | 平均步数(L1–L3) | 格式错误 | 每题秒数 |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in runs:
        s = table[r["run"]["name"]]
        lv = " | ".join(f"{a}/{b}" for a, b in s["levels"].values())
        model = r["records"][0]["trajectory"]["model"]
        g = f"{s['grounding_rate']:.0%}（{s['claims'] - s['ungrounded']}/{s['claims']}）" \
            if s["grounding_rate"] is not None else "—"
        md.append(f"| {r['run']['name']} | {model} | {'有' if r['run']['tools'] else '无'} "
                  f"| **{s['pass']}/{s['n']}** | {lv} | {pct(*s['basic'])} | {pct(*s['reliable'])} "
                  f"| {s['answer_pass']}/{s['n']} | {g} | {s['avg_steps_L1_L3']:.2f} | {s['format_errors']} "
                  f"| {s['avg_seconds']:.1f} |")
    md += ["", "- **通过**：tools / args / answer / grounded 四项检查全过；",
           "- **只看答案**：不管用没用工具、参数对不对，只看最终回答的结论和数值对不对（对照组主要看这一列）；",
           "- **溯源率**：答案中的数据断言（带小数点的数、≥10 的整数、百分数）能在问题或工具返回中找到出处的比例。", "",
           "## 只看答案（逐级）", "",
           "| 配置 | L1 | L2 | L3 | L4 | 合计 |", "|---|---:|---:|---:|---:|---:|"]
    for name in names:
        s = table[name]
        md.append(f"| {name} | " + " | ".join(f"{a}/{b}" for a, b in s["answer_levels"].values())
                  + f" | {s['answer_pass']}/{s['n']} |")
    md += ["", "## 各项检查的失败题数", "",
           "| 配置 | tools | args | answer | grounded | 工具报错步数 | 步数用尽强制收尾 | 漏写标签的调用（题数 / 其中通过） |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        s = table[name]
        cf = s["check_fail"]
        md.append(f"| {name} | {cf['tools']} | {cf['args']} | {cf['answer']} | {cf['grounded']} "
                  f"| {s['tool_errors']} | {s['forced_summary']} "
                  f"| {s['lenient_calls']}（{s['lenient_cases']} / {s['lenient_cases_passed']}） |")

    md += ["", "## 逐题结果", "", "| 题号 | 类别 | 问题 | " + " | ".join(names) + " |",
           "|---|---|---|" + "---|" * len(names)]
    verdicts = {r["run"]["name"]: {x["judgment"]["id"]: x["judgment"] for x in r["records"]} for r in runs}
    for case in suite["cases"]:
        q = case["question"] if len(case["question"]) <= 36 else case["question"][:35] + "…"
        cells = []
        for name in names:
            j = verdicts[name].get(case["id"])
            cells.append("—" if j is None else ("✓" if j["pass"] else "✗"))
        md.append(f"| {case['id']} | {case.get('tag', '')} | {q.replace('|', '/')} | " + " | ".join(cells) + " |")

    md += ["", "## 失败原因", ""]
    for r in runs:
        md += [f"### {r['run']['name']}", ""]
        fails = [x for x in r["records"] if not x["judgment"]["pass"]]
        if not fails:
            md += ["全部通过。", ""]
            continue
        for x in fails:
            j, t = x["judgment"], x["trajectory"]
            calls = "、".join(f"{s['tool'] or '格式错误'}" + ("" if s["ok"] else f"({s['error_type']})")
                             for s in t["steps"]) or "无"
            answer = t["final_answer"].replace("\n", " ")
            answer = answer if len(answer) <= 80 else answer[:80] + "…"
            md.append(f"- **{j['id']}**：{'；'.join(j['reasons'])}。调用：{calls}。回答：{answer}")
        md.append("")

    write_json(resolve("results/summary.json"), table)
    resolve("results/summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:9 + len(runs)]))


if __name__ == "__main__":
    summarize()
