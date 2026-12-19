"""ReAct 循环：问模型 → 执行它要的搜索 / 读网页 → 把结果作为 tool 消息回填 → 再问，直到模型直接回答。

结构与 week09 agent/react.py 相同；循环不认识具体工具，工具来自 Registry，模型来自 llm。
"""

import json
import time

from tools import now_beijing

SYSTEM_PROMPT = """你是一个能联网搜索的中文助手。现在是北京时间 {now}。

你有两个工具：web_search（搜索互联网）和 fetch_page（打开网页读正文）。

工作原则：
1. 涉及实时或近期信息（新闻、价格、天气、版本发布、赛事、政策）、你不确定的事实、或用户要求给出处的问题，
   先搜索再回答，不要凭记忆作答。你的训练数据有截止日期，问「最新」「现在」「今年」的一律要搜。
2. 搜索词用简短关键词。结果不理想就换关键词或换角度再搜，不要重复完全相同的搜索。
   几个互不依赖的子问题可以同时发起多个搜索。
3. 摘要只是片段。需要具体数字、日期、原话时，用 fetch_page 打开最相关的 1–2 个结果核实。
4. 优先采信官方网站和权威媒体。注意每条信息的发布日期，旧信息要标明时间；
   来源之间说法不一致时，说明分歧并分别注明出处。
5. 只根据工具返回的内容陈述事实，工具没给出的不要编造；搜不到、打不开就如实说明。
6. 不需要联网的问题（问候、常识、翻译、写作、简单计算）直接回答，不要调用工具。
7. 用中文回答，先给结论，再给必要的细节。用到网络信息时，在相关句子后标注 [1]、[2]，
   并在末尾列出「来源」：编号、网页标题、链接。

最多可以调用 {max_steps} 次工具。"""

SYSTEM_PROMPT_NO_TOOLS = """你是一个中文助手。现在是北京时间 {now}。你不能联网，只能靠自己已有的知识回答。
不确定或可能过时的信息请明确说明，回答要简洁。"""

CLOSING = ("（系统提示）工具调用次数已用完（{used}/{max_steps}）。请只根据上面已经拿到的信息回答用户，"
           "并照常列出来源；没查到的部分明确说没查到，不要编造。不要再调用工具。")


def run_agent(question, llm, registry, *, history=None, tools_enabled=True, max_steps=8, emit=None):
    """跑一个问题，返回轨迹 dict。history 是之前几轮的 [user, assistant, ...] 消息，用于多轮追问。"""
    emit = emit or (lambda _event: None)
    tools = registry.specs() if tools_enabled else None
    registry.allow_urls_in(question)   # 用户给的链接允许直接打开
    t = now_beijing()
    now = t.strftime("%Y-%m-%d %H:%M") + "，星期" + "一二三四五六日"[t.weekday()]
    system = (SYSTEM_PROMPT if tools_enabled else SYSTEM_PROMPT_NO_TOOLS).format(now=now, max_steps=max_steps)
    messages = [{"role": "system", "content": system}, *(history or []), {"role": "user", "content": question}]
    traj = {"question": question, "model": llm.name, "tools_enabled": tools_enabled, "max_steps": max_steps,
            "steps": [], "final_answer": "", "llm_calls": 0, "forced_summary": False,
            "tokens": {"prompt": 0, "completion": 0}, "llm_ms": 0.0, "tool_ms": 0.0}
    started = time.perf_counter()

    def ask(msgs, with_tools):
        reply = llm.chat(msgs, tools=with_tools)
        traj["llm_calls"] += 1
        traj["llm_ms"] += reply.latency_ms
        for k in ("prompt", "completion"):
            traj["tokens"][k] += reply.usage.get(k, 0)
        return reply

    used = 0
    while used < max_steps:
        reply = ask(messages, tools)
        if not reply.tool_calls:
            traj["final_answer"] = reply.content
            break
        calls = reply.tool_calls[:max_steps - used]   # 一次要的调用超过剩余步数时，多出的不执行
        # 先回填整条 assistant 消息（含全部 tool_calls），再逐条追加 tool 结果，消息序列才合法
        messages.append({"role": "assistant", "content": reply.content,
                         "tool_calls": [{"id": c["id"], "type": "function",
                                         "function": {"name": c["name"], "arguments": c["arguments"]}}
                                        for c in calls]})
        for c in calls:
            used += 1
            try:
                args = json.loads(c["arguments"])
            except json.JSONDecodeError as e:
                args = None
                res = {"ok": False, "content": f"【参数错误】参数不是合法 JSON：{e.msg}。请传 JSON 对象重新调用。",
                       "error_type": "param_error", "latency_ms": 0.0, "data": None}
            else:
                res = registry.dispatch(c["name"], args)
            traj["tool_ms"] += res["latency_ms"]
            step = {"step": used, "thought": reply.content, "tool": c["name"], "args": args,
                    "raw_args": c["arguments"], "observation": res["content"], "ok": res["ok"],
                    "error_type": res["error_type"], "latency_ms": res["latency_ms"], "data": res.get("data")}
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
