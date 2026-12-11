"""工具返回消息的统一构造器。

工具的返回值会被原样拼进上下文，是写给模型看的提示词，不是给人看的日志。
沿用课程 tools/messages.py 的四条规则：

1. 失败消息写清三件事：发生了什么、为什么、下一步怎么办；
2. 「查不到」（empty）与「调用出错」（exec_error / param_error）分开措辞；
3. 成功消息带上来源（哪个模型、在什么数据上训练）和数值的含义；
4. 长列表截断，并说明一共有多少条。

参数错误必须给出正确写法示例，否则模型往往会把同样的参数再发一遍。
"""

ERROR_TYPES = ("param_error", "exec_error", "empty", "timeout")


def num(value, digits=4):
    """数值格式化：不加千分位逗号，模型抄写带逗号的数字容易漏位。"""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def ok_block(tag, headline, lines=None, source=None, note=None):
    out = [f"【{tag}】{headline}"]
    out.extend(lines or [])
    if source:
        out.append(f"来源：{source}")
    if note:
        out.append(note)
    return "\n".join(out)


def empty_block(tag, what, reasons, next_steps):
    """调用成功但没有结果。要说明这不是故障，否则模型会反复重试或自己补一个答案。"""
    lines = [f"【{tag}·无结果】{what}。这不是故障，工具已正常运行。"]
    if reasons:
        lines.append("可能原因：" + "；".join(reasons) + "。")
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：没有结果就如实告诉用户，不要自己编一个结果。")
    return "\n".join(lines)


def fail_block(tag, reason, next_steps):
    lines = [f"【{tag}·调用失败】{reason}"]
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：这次调用没有产生结果，不要据此编造数值或结论。")
    return "\n".join(lines)


def param_block(tool, field, expected, got, example=None):
    lines = [f"【参数错误】{tool} 的参数 {field} 不合法：期望 {expected}，收到 {got!r}。"]
    if example:
        lines.append(f"正确写法示例：{example}")
    lines.append("下一步：按上面的格式改正参数后重新调用。")
    return "\n".join(lines)


def result(ok, content, error_type=None, data=None):
    """所有工具都返回这一种结构；latency_ms 由 registry.dispatch 统一补上。"""
    if error_type is not None and error_type not in ERROR_TYPES:
        raise ValueError(f"未知的 error_type：{error_type}")
    return {"ok": bool(ok), "content": content, "error_type": error_type, "data": data}
