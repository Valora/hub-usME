"""工具注册表：schema 在这里定义一次，dispatch 在这里执行一次。

description 是写给模型看的：模型完全靠它决定调哪个工具、怎么填参数。
所以每条描述都写「什么时候用」「什么时候不用」，参数描述里给出例子。

dispatch 永不抛异常：失败也要变成结构化结果回填给模型，
否则一次报错就把整条循环打断，看不到「失败后模型会怎么做」。

失败注入（inject）只给评测用：L3 题需要「失败一定发生」，分数才可复现。
"""

import time

from . import model_tools
from .calculator import calculator
from .messages import fail_block, result

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "精确计算一个数学算式。凡是需要得到具体数值的计算（四则运算、百分比、乘方、开方、"
                           "对数、三角函数、四舍五入）都必须用它，不要心算。一次只传一个算式；"
                           "多步计算可以多次调用，把上一步的结果填进下一步。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "只含数字、运算符和函数的算式，不能带单位或汉字。"
                                       "运算符 + - * / // % **，函数 sqrt round log ln exp sin cos tan "
                                       "floor ceil factorial abs min max，常量 pi e。"
                                       "例：(4.1-3.2)/3.2*100、1280*0.85-50、round(sqrt(2)*pi, 4)",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_sentiment",
            "description": "判断一段中文评论是正面还是负面，返回结论和概率。模型在酒店评论上训练，"
                           "适合住宿、餐饮、服务类评价。一次只分析一条评论，多条评论请分别调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "要分析的评论原文，原样传入，不要改写或概括"}
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_entities",
            "description": "从一段中文文本中抽取命名实体，共 10 类：人名、地址、公司、组织机构、政府机构、"
                           "职位、景点、书名、游戏、影视作品。用于「找出文中的人名/地名/公司」这类问题。"
                           "文本最长 510 字。",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "要抽取实体的原文，原样传入，不要改写"}
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "text_similarity",
            "description": "判断两个中文问句是否在问同一件事（是否同义），返回结论和同义概率。"
                           "用于「这两个问题是不是一个意思」这类问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "sentence1": {"type": "string", "description": "第一个问句，原样传入"},
                    "sentence2": {"type": "string", "description": "第二个问句，原样传入"},
                },
                "required": ["sentence1", "sentence2"],
            },
        },
    },
]

TOOL_NAMES = [s["function"]["name"] for s in TOOL_SPECS]
_REQUIRED = {s["function"]["name"]: s["function"]["parameters"]["required"] for s in TOOL_SPECS}
_PROPS = {s["function"]["name"]: list(s["function"]["parameters"]["properties"]) for s in TOOL_SPECS}

_INJECTED = {
    "exec_error": ("工具后端出错：模型服务暂时不可用（评测注入的故障）",
                   ["告诉用户这个工具暂时不可用", "不要自己给出这个工具本该给出的结论或数值"]),
    "timeout": ("调用超时：模型服务在 10 秒内没有响应（评测注入的故障）",
                ["可以重试一次", "再次超时就如实告诉用户暂时无法完成，不要自己编一个结果"]),
}


class Registry:
    """持有 ModelHub 与失败注入状态。一次评测题用一个注入配置，题与题之间互不影响。"""

    def __init__(self, hub):
        self.hub = hub
        self._inject = None
        self._inject_left = 0

    def specs(self, names=None):
        if names is None:
            return TOOL_SPECS
        return [s for s in TOOL_SPECS if s["function"]["name"] in set(names)]

    def set_injection(self, spec=None):
        """spec = {"tool": 名称, "kind": exec_error|timeout, "times": 失败次数（缺省为一直失败）}。"""
        self._inject = spec
        self._inject_left = (spec or {}).get("times", -1)

    def _injected(self, name):
        if not self._inject or self._inject["tool"] != name or self._inject_left == 0:
            return None
        self._inject_left -= 1
        reason, steps = _INJECTED[self._inject["kind"]]
        return result(False, fail_block(name, reason, steps), self._inject["kind"])

    def dispatch(self, name, args):
        started = time.perf_counter()
        res = self._dispatch(name, args)
        res["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return res

    def _dispatch(self, name, args):
        if name not in _REQUIRED:
            content = fail_block("工具不存在", f"没有名为 {name!r} 的工具。",
                                 ["只能调用这几个工具：" + "、".join(TOOL_NAMES)])
            return result(False, content, "param_error")
        if not isinstance(args, dict):
            content = fail_block(name, f"参数必须是 JSON 对象，收到的是 {type(args).__name__}。",
                                 ["按 {\"参数名\": 值} 的格式重新调用"])
            return result(False, content, "param_error")
        missing = [k for k in _REQUIRED[name] if k not in args]
        unknown = [k for k in args if k not in _PROPS[name]]
        if missing or unknown:
            problems = ([f"缺少参数 {', '.join(missing)}"] if missing else []) + \
                       ([f"多出了不认识的参数 {', '.join(unknown)}"] if unknown else [])
            content = fail_block(name, "；".join(problems) + "。",
                                 [f"{name} 的参数只有：{', '.join(_PROPS[name])}，按这个名字重新调用"])
            return result(False, content, "param_error")
        injected = self._injected(name)
        if injected is not None:
            return injected
        try:
            if name == "calculator":
                return calculator(args["expression"])
            if name == "analyze_sentiment":
                return model_tools.analyze_sentiment(self.hub, args["text"])
            if name == "extract_entities":
                return model_tools.extract_entities(self.hub, args["text"])
            threshold = self.hub.cfg["tools"]["similarity"]["threshold"]
            return model_tools.text_similarity(self.hub, args["sentence1"], args["sentence2"], threshold)
        except Exception as e:   # 兜底：模型加载失败、显存不足等
            content = fail_block(name, f"工具执行异常：{type(e).__name__}: {e}",
                                 ["告诉用户这个工具暂时不可用", "不要自己编一个结果"])
            return result(False, content, "exec_error")
