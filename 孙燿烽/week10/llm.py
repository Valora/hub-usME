"""DeepSeek API 客户端（OpenAI 兼容 /chat/completions），沿用 week09 的 DeepSeekAPI。

返回统一的 Reply；消息一律按 OpenAI 格式保存，循环只认这一种格式。
API key：环境变量 DEEPSEEK_API_KEY 优先，其次 week10/.env（已在 .gitignore 中）。
"""

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass
class Reply:
    content: str                                    # 工具调用之外的文字（思考或最终回答）
    tool_calls: list = field(default_factory=list)  # [{id, name, arguments(JSON 字符串)}]
    usage: dict = field(default_factory=dict)       # {prompt, completion}
    latency_ms: float = 0.0


class FatalAPIError(RuntimeError):
    """鉴权失败、余额不足、模型名错误等重试无意义的错误。"""


def find_api_key():
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    env_file = ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.strip().partition("=")
            if name.strip() == "DEEPSEEK_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit("未找到 DEEPSEEK_API_KEY：请设置环境变量，或在 week10/.env 里写一行 DEEPSEEK_API_KEY=sk-...")
    return key


class DeepSeekAPI:
    def __init__(self, cfg):
        self.cfg = cfg
        self.name = cfg["model"]
        self.key = find_api_key()

    def _post(self, payload):
        req = urllib.request.Request(
            self.cfg["base_url"].rstrip("/") + "/chat/completions", method="POST",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                     "User-Agent": "week10-homework"})
        with urllib.request.urlopen(req, timeout=self.cfg["timeout_seconds"]) as resp:
            return json.load(resp)

    def chat(self, messages, tools=None):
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
                             usage={"prompt": usage.get("prompt_tokens", 0),
                                    "completion": usage.get("completion_tokens", 0)},
                             latency_ms=round((time.perf_counter() - start) * 1000, 1))
            time.sleep(2 ** attempt)
        raise RuntimeError(f"API 重试 {self.cfg['retries']} 次仍失败：{last}")
