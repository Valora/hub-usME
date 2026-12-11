"""两种 LLM 后端，对循环暴露同一个接口：chat(messages, tools) → Reply。

消息一律按 OpenAI 格式保存（assistant.tool_calls[].function.arguments 是 JSON 字符串，
tool 消息带 tool_call_id），循环只认这一种格式；差别都收在后端里：

- LocalQwen：本地 Qwen2.5-Instruct。tools 交给 chat template，模板会把 schema 写进 system，
  并要求模型用 <tool_call>{"name": ..., "arguments": {...}}</tool_call> 回复；
  这里负责把生成的文本再解析回结构化的 tool_calls。解析失败如实记为 format_error，不做猜测性修复。
- DeepSeekAPI：OpenAI 兼容接口，tool_calls 由服务端解析好返回。
"""

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


@dataclass
class Reply:
    content: str                                   # 工具调用之外的文字（思考或最终回答）
    tool_calls: list = field(default_factory=list)  # [{id, name, arguments(str)}]
    format_errors: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)       # {prompt, completion}
    raw: str = ""
    latency_ms: float = 0.0


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)


def _bare_call(text, tool_names):
    """整条回复恰好是一个 {"name": 已知工具, "arguments": {...}} 对象（可带 ```json 围栏）时，视为漏写标签的调用。

    小模型常见的格式偏差。意图没有歧义，所以接受，但标记 lenient=True 单独计数，
    评测里能看出「有多少题靠这条宽容规则才调用成功」。
    """
    body = text.strip()
    fenced = _FENCE.match(body)
    if fenced:
        body = fenced.group(1)
    if not (body.startswith("{") and body.endswith("}")):
        return None
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or set(obj) != {"name", "arguments"} or obj["name"] not in tool_names \
            or not isinstance(obj["arguments"], dict):
        return None
    return obj


def parse_tool_calls(text, id_prefix="call", tool_names=()):
    """从 Qwen 的生成文本里取出 <tool_call> 块。返回 (正文, tool_calls, format_errors)。

    正文 = 第一个 <tool_call> 之前的文字。缺少 </tool_call>（生成被截断）也照样尝试解析。
    """
    first = text.find("<tool_call>")
    if first < 0:
        bare = _bare_call(text, tool_names)
        if bare:
            return "", [{"id": f"{id_prefix}_0", "name": bare["name"], "lenient": True,
                         "arguments": json.dumps(bare["arguments"], ensure_ascii=False)}], []
    content = (text if first < 0 else text[:first]).strip()
    calls, errors = [], []
    for i, m in enumerate(_CALL.finditer(text)):
        body = m.group(1).strip()
        try:
            obj = json.loads(body)
        except json.JSONDecodeError as e:
            errors.append({"raw": body, "error": f"不是合法 JSON：{e.msg}（第 {e.pos} 个字符）"})
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            errors.append({"raw": body, "error": "缺少字符串类型的 name 字段"})
            continue
        args = obj.get("arguments", {})
        # 少数情况下模型把 arguments 写成 JSON 字符串；保持原样交给 dispatch 前再解析
        calls.append({"id": f"{id_prefix}_{i}", "name": obj["name"],
                      "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)})
    return content, calls, errors


def _template_messages(messages):
    """OpenAI 格式 → Qwen 模板需要的格式：模板对 arguments 做 tojson，所以要先还原成 dict。"""
    out = []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                raw = tc["function"]["arguments"]
                try:
                    args = json.loads(raw)
                except (TypeError, json.JSONDecodeError):
                    args = {"_unparsed": raw}
                calls.append({"type": "function", "function": {"name": tc["function"]["name"], "arguments": args}})
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    return out


class LocalQwen:
    def __init__(self, path, device, max_new_tokens=512):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        self.torch = torch
        self.name = Path(path).name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            local_files_only=True).to(device).eval()
        # 贪心解码，并关掉官方 generation_config 里的 repetition_penalty=1.1：
        # 工具参数要逐字照抄用户给的原文，重复惩罚会让模型在抄写时改字。
        self.gen = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens,
                                    repetition_penalty=1.0,
                                    eos_token_id=self.model.generation_config.eos_token_id,
                                    pad_token_id=self.tokenizer.pad_token_id)

    def prompt(self, messages, tools=None):
        return self.tokenizer.apply_chat_template(_template_messages(messages), tools=tools or None,
                                                  add_generation_prompt=True, tokenize=False)

    def chat(self, messages, tools=None, call_index=0):
        torch = self.torch
        text = self.prompt(messages, tools)
        enc = self.tokenizer(text, return_tensors="pt").to(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**enc, generation_config=self.gen)
        new = out[0, enc["input_ids"].shape[1]:]
        raw = self.tokenizer.decode(new, skip_special_tokens=True)
        names = [t["function"]["name"] for t in tools or []]
        content, calls, errors = parse_tool_calls(raw, id_prefix=f"call{call_index}", tool_names=names)
        if not tools:
            # 没给工具时模型偶尔仍会模仿 <tool_call> 格式；这时它就是最终回答的一部分
            content, calls, errors = raw.strip(), [], []
        return Reply(content=content, tool_calls=calls, format_errors=errors, raw=raw,
                     usage={"prompt": int(enc["input_ids"].shape[1]), "completion": int(new.shape[0])},
                     latency_ms=round((time.perf_counter() - start) * 1000, 1))


class FatalAPIError(RuntimeError):
    """鉴权失败、模型名错误等重试无意义的错误。"""


def find_api_key():
    """环境变量 DEEPSEEK_API_KEY 优先，其次 week09/.env（已在 .gitignore 中）。"""
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    env_file = ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.strip().partition("=")
            if name.strip() == "DEEPSEEK_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit("未找到 DEEPSEEK_API_KEY：请设置环境变量，或写进 week09/.env")
    return key


class DeepSeekAPI:
    def __init__(self, api_cfg):
        self.cfg = api_cfg
        self.name = api_cfg["model"]
        self.key = find_api_key()

    def _post(self, payload):
        req = urllib.request.Request(
            self.cfg["base_url"].rstrip("/") + "/chat/completions", method="POST",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                     "User-Agent": "week09-homework"})
        with urllib.request.urlopen(req, timeout=self.cfg["timeout_seconds"]) as resp:
            return json.load(resp)

    def chat(self, messages, tools=None, call_index=0):
        payload = {"model": self.cfg["model"], "messages": messages, "temperature": 0.0,
                   "max_tokens": self.cfg["max_tokens"], "stream": False} | self.cfg.get("extra_body", {})
        if tools:
            payload |= {"tools": tools, "tool_choice": "auto"}
        last = ""
        for attempt in range(self.cfg["retries"]):
            start = time.perf_counter()
            try:
                body = self._post(payload)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                if e.code in (400, 401, 402, 403, 404, 422):
                    raise FatalAPIError(f"HTTP {e.code}: {detail}") from e
                last = f"HTTP {e.code}: {detail}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                last = f"{type(e).__name__}: {e}"
            else:
                msg = body["choices"][0]["message"]
                calls = [{"id": tc["id"], "name": tc["function"]["name"],
                          "arguments": tc["function"].get("arguments") or "{}"}
                         for tc in msg.get("tool_calls") or []]
                usage = body.get("usage", {})
                return Reply(content=(msg.get("content") or "").strip(), tool_calls=calls,
                             raw=json.dumps(msg, ensure_ascii=False),
                             usage={"prompt": usage.get("prompt_tokens", 0),
                                    "completion": usage.get("completion_tokens", 0)},
                             latency_ms=round((time.perf_counter() - start) * 1000, 1))
            time.sleep(2 ** attempt)
        raise RuntimeError(f"API 重试 {self.cfg['retries']} 次仍失败：{last}")


def build_llm(cfg, backend, model=None, device=None):
    if backend == "api":
        return DeepSeekAPI(cfg["llm"]["api"])
    model = model or cfg["llm"]["default_local"]
    path = (ROOT / cfg["llm"]["local_models"][model]).resolve()
    return LocalQwen(path, device, cfg["llm"]["max_new_tokens"])
