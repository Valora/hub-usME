"""ReAct 循环：问模型 → 解析工具调用 → 执行 → 回填观察 → 再问，直到模型不再调用工具。

循环本身不认识任何具体工具，也不认识后端：工具来自 Registry，模型来自 build_llm。
本地 Qwen 和 DeepSeek API 走的是同一段循环、同一份轨迹格式，评测才能直接对比。
"""

import json
import time
from datetime import date

SYSTEM_PROMPT = """你是一个会使用工具的中文助手。今天是 {today}。

你有四个工具：calculator（精确计算）、analyze_sentiment（评论情感分析）、
extract_entities（人名/地名/公司等实体抽取）、text_similarity（两个问句是否同义）。

工作原则：
1. 需要具体数值的计算一律调用 calculator，不要心算。后一步要用到前一步的结果时，
   先只调用第一步，拿到结果后再调用下一步，不要自己预先猜测中间结果。
2. 判断评论情感、抽取实体、判断两个问句是否同义时，调用对应工具，以工具结果为准，原文照抄传给工具。
3. 工具返回失败或无结果时，如实告诉用户原因，不要自己编造结果或数值。
4. 同一个调用失败两次就不要再原样重试。
5. 不需要工具的问题（问候、常识、翻译等）直接回答；工具做不到的事（查询实时信息、预测未来、
   查个人隐私等）直接说明做不到，不要硬调工具。
6. 回答要简洁，引用工具给出的结论和数值。

最多允许调用 {max_steps} 次工具。"""

SYSTEM_PROMPT_NO_TOOLS = """你是一个中文助手。今天是 {today}。你没有任何工具可用，只能靠自己回答。
做不到的事请直接说明，回答要简洁。"""

FORMAT_HINT = ("（系统提示）你上一条回复里的工具调用格式不正确：{error}。"
               '请严格按 <tool_call>{{"name": 工具名, "arguments": {{参数名: 值}}}}</tool_call> 的格式重新调用，'
               "或者直接回答用户。")

CLOSING = ("（系统提示）工具调用次数已用完（{used}/{max_steps}）。请只根据上面已经拿到的信息回答用户；"
           "拿不到的部分明确说拿不到，不要编造。不要再调用工具。")


def _parse_args(raw):
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError as e:
        return None, f"参数不是合法 JSON：{e.msg}"
    return args, None


def run_agent(question, llm, registry, *, tools_enabled=True, max_steps=6, emit=None):
    """跑一题，返回轨迹 dict。emit(event) 每完成一步回调一次，main.py 用它实时打印。"""
    emit = emit or (lambda _event: None)
    tools = registry.specs() if tools_enabled else None
    system = (SYSTEM_PROMPT if tools_enabled else SYSTEM_PROMPT_NO_TOOLS).format(
        today=date.today().isoformat(), max_steps=max_steps)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    traj = {"question": question, "model": llm.name, "tools_enabled": tools_enabled, "max_steps": max_steps,
            "steps": [], "final_answer": "", "llm_calls": 0, "format_errors": 0, "lenient_calls": 0,
            "forced_summary": False,
            "tokens": {"prompt": 0, "completion": 0}, "llm_ms": 0.0, "tool_ms": 0.0}
    started = time.perf_counter()

    def ask(msgs, with_tools):
        reply = llm.chat(msgs, tools=with_tools, call_index=traj["llm_calls"])
        traj["llm_calls"] += 1
        traj["llm_ms"] += reply.latency_ms
        for k in ("prompt", "completion"):
            traj["tokens"][k] += reply.usage.get(k, 0)
        return reply

    used = 0
    while used < max_steps:
        reply = ask(messages, tools)
        if reply.format_errors and not reply.tool_calls:
            # 模型想调工具但格式坏了：记一步，把错误原因告诉它，给一次改正的机会
            used += 1
            traj["format_errors"] += len(reply.format_errors)
            err = reply.format_errors[0]
            step = {"step": used, "thought": reply.content, "tool": None, "args": None, "raw_args": err["raw"],
                    "observation": FORMAT_HINT.format(error=err["error"]), "ok": False,
                    "error_type": "format_error", "latency_ms": 0.0}
            traj["steps"].append(step)
            emit({"type": "step", "step": step})
            messages.append({"role": "assistant", "content": reply.raw})
            messages.append({"role": "user", "content": step["observation"]})
            continue
        if not reply.tool_calls:
            traj["final_answer"] = reply.content
            break
        traj["format_errors"] += len(reply.format_errors)
        calls = reply.tool_calls[:max_steps - used]   # 一次吐出超过剩余步数的调用时，多出的不执行
        # 先把整条 assistant 消息（含全部 tool_calls）回填，再逐条追加 tool 结果，消息序列才合法
        messages.append({"role": "assistant", "content": reply.content,
                         "tool_calls": [{"id": c["id"], "type": "function",
                                         "function": {"name": c["name"], "arguments": c["arguments"]}}
                                        for c in calls]})
        for c in calls:
            used += 1
            args, err = _parse_args(c["arguments"])
            if err:
                res = {"ok": False, "content": f"【参数错误】{err}。请传 JSON 对象。", "error_type": "param_error",
                       "latency_ms": 0.0}
            else:
                res = registry.dispatch(c["name"], args)
            traj["tool_ms"] += res["latency_ms"]
            traj["lenient_calls"] += bool(c.get("lenient"))
            step = {"step": used, "thought": reply.content, "tool": c["name"], "args": args,
                    "raw_args": c["arguments"], "observation": res["content"], "ok": res["ok"],
                    "error_type": res["error_type"], "latency_ms": res["latency_ms"],
                    "lenient": bool(c.get("lenient"))}
            traj["steps"].append(step)
            emit({"type": "step", "step": step})
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": res["content"]})
    else:
        # 步数用尽：不给收尾机会的话，前面查到的东西全白费。再问一次，这次不带工具。
        traj["forced_summary"] = True
        closing = messages + [{"role": "user", "content": CLOSING.format(used=used, max_steps=max_steps)}]
        traj["final_answer"] = ask(closing, None).content

    traj["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
    traj["llm_ms"] = round(traj["llm_ms"], 1)
    traj["tool_ms"] = round(traj["tool_ms"], 1)
    emit({"type": "final", "trajectory": traj})
    return traj
