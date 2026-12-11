"""规则判分：只看轨迹和最终回答，不用 LLM 当裁判，同一条轨迹永远得同一个分。

每题四项检查，全部通过才算通过：
  tools    该调的工具调了、调用次数在范围内；L4 题一次都不许调
  args     参数对：calculator 按表达式实际算出的值核对（写法不限），文本工具核对原文片段
  answer   答案包含期望结论 / 数值，不含禁用说法
  grounded 题目要求时，答案里的每个数据断言都要在问题或工具返回里有出处（溯源）

溯源（grounding）对所有题都计算并汇总成溯源率，只在标了 grounded 的题里参与判定：
  数据断言 = 带小数点的数、≥10 的整数、带 % 的数；
  出处 = 问题原文、工具返回里的数，允许四舍五入（按答案里的小数位数）和 ×100 / ÷100（概率 ↔ 百分数）。
"""

import re
from datetime import date

from tools.calculator import CalcError, evaluate

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_NUMBER = re.compile(r"\d+(?:\.\d+)?(%?)")


def _norm(text):
    return re.sub(r"\s+", "", str(text)).lower()


def numbers(text):
    """返回 [(数值, 小数位数, 是否带 %)]；不区分正负（「1280-50」里的 - 是减号）。"""
    text = _THOUSANDS.sub("", text or "")
    out = []
    for m in _NUMBER.finditer(text):
        raw = m.group(0).rstrip("%")
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        out.append((float(raw), decimals, bool(m.group(1))))
    return out


def claims(answer):
    """答案中的数据断言。个位整数（「2 个」「第 1 条」）不算，否则计数和序号会淹没真正的数值。"""
    return [(v, d) for v, d, pct in numbers(answer) if d > 0 or v >= 10 or pct]


def grounded(value, decimals, sources):
    tol = 0.5 * 10 ** -decimals + 1e-9
    for s in sources:
        for c in (s, s * 100, s / 100):
            if abs(value - c) <= tol + 1e-9 * abs(c):
                return True
    return False


def grounding(traj, question):
    sources = [v for v, _, _ in numbers(question)]
    sources += [v for s in traj["steps"] for v, _, _ in numbers(s["observation"])]
    sources += [v for v, _, _ in numbers(date.today().isoformat())]
    found = claims(traj["final_answer"])
    missing = [v for v, d in found if not grounded(v, d, sources)]
    return len(found), missing


def _calc_values(steps):
    out = []
    for s in steps:
        if s["tool"] == "calculator" and s["ok"] and isinstance(s["args"], dict):
            try:
                out.append(evaluate(s["args"].get("expression"))[1])
            except CalcError:
                pass
    return out


def _check_arg(check, steps):
    calls = [s for s in steps if s["tool"] == check["tool"] and isinstance(s["args"], dict)]
    if check["tool"] == "calculator":
        targets = check.get("value_any") or [check["value"]]
        tol = check.get("tol", 1e-9)
        return any(abs(v - t) <= tol for v in _calc_values(steps) for t in targets)
    if "pair" in check:
        a, b = (_norm(x) for x in check["pair"])
        for s in calls:
            s1, s2 = _norm(s["args"].get("sentence1", "")), _norm(s["args"].get("sentence2", ""))
            if (a in s1 and b in s2) or (a in s2 and b in s1):
                return True
        return False
    return any(_norm(check["contains"]) in _norm(s["args"].get(check["field"], "")) for s in calls)


def _match(item, answer, answer_numbers):
    if isinstance(item, dict):
        tol = item.get("tol", 1e-9 * max(1.0, abs(item["number"])))
        return any(abs(v - item["number"]) <= tol for v in answer_numbers)
    return _norm(item) in _norm(answer)


def check_answer(case, answer):
    reasons = []
    vals = [v for v, _, _ in numbers(answer)]
    if not answer.strip():
        return ["答案为空"]
    for group in case.get("answer", []):
        if not any(_match(item, answer, vals) for item in group):
            shown = [i["number"] if isinstance(i, dict) else i for i in group]
            reasons.append(f"答案缺少 {shown} 中的任何一个")
    for bad in case.get("answer_not", []):
        if _norm(bad) in _norm(answer):
            reasons.append(f"答案出现了不该有的「{bad}」")
    return reasons


def judge(case, traj):
    steps = traj["steps"]
    called = [s["tool"] for s in steps]
    reasons = {"tools": [], "args": [], "answer": [], "grounded": []}

    if case.get("no_tools") and steps:
        reasons["tools"].append(f"不该调用工具，却调用了 {len(steps)} 次：{called}")
    for tool in case.get("expect_tools", []):
        if tool not in called:
            reasons["tools"].append(f"没有调用 {tool}")
    for tool, n in case.get("min_calls", {}).items():
        if called.count(tool) < n:
            reasons["tools"].append(f"{tool} 调用 {called.count(tool)} 次，少于 {n} 次")
    for tool, n in case.get("max_calls", {}).items():
        if called.count(tool) > n:
            reasons["tools"].append(f"{tool} 调用 {called.count(tool)} 次，超过 {n} 次（失败后原样重试）")

    for check in case.get("arg_checks", []):
        if not _check_arg(check, steps):
            what = check.get("value_any") or check.get("value") or check.get("pair") or check.get("contains")
            reasons["args"].append(f"{check['tool']} 没有一次调用的参数符合 {what}")

    reasons["answer"] = check_answer(case, traj["final_answer"])

    n_claims, missing = grounding(traj, case["question"])
    if case.get("grounded") and missing:
        reasons["grounded"].append(f"答案中的数值 {missing} 在问题和工具返回中都找不到出处")

    passed = {k: not v for k, v in reasons.items()}
    return {
        "id": case["id"], "level": case["level"], "tag": case.get("tag"),
        "pass": all(passed.values()),
        # 只看答案：不管用没用工具，结论对不对。不给工具的对照组主要看这一项
        "answer_pass": passed["answer"] and passed["grounded"],
        "checks": passed,
        "reasons": [r for v in reasons.values() for r in v],
        "claims": n_claims, "ungrounded": missing,
        "steps": len(steps), "tool_errors": sum(not s["ok"] for s in steps),
        "format_errors": traj["format_errors"], "lenient_calls": traj.get("lenient_calls", 0),
        "forced_summary": traj["forced_summary"],
        "seconds": traj["total_ms"] / 1000,
    }
