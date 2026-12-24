"""一个最小的 skill harness：发现 skill → 只把名字和描述告诉模型 → 模型需要时再加载正文、附件，运行脚本。

三级渐进式加载：
  1. 启动时只读 SKILL.md 开头的 name / description，写进系统提示；
  2. 模型判断任务匹配后调用 load_skill，正文才进入上下文；
  3. 正文里提到的参考文件用 read_skill_file 读；脚本用 run_skill_script 执行，进入上下文的只有输出。

harness 不认识任何具体的 skill：往 skills/ 里放一个新目录就能用，不用改代码。
"""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

SYSTEM_PROMPT = """你是一个中文助手，可以使用 skill（技能）。skill 是针对某类任务写好的操作说明，可能附带参考文件和脚本。

可用的 skill：
{catalog}

规则：
1. 用户的任务符合某个 skill 的描述时，先用 load_skill 加载它，再严格按说明执行；都不符合就直接回答，不要加载。
2. 说明里提到的参考文件用 read_skill_file 读取，脚本用 run_skill_script 运行。只在说明要求时才读。
3. 只根据工具返回的内容陈述事实。工具失败时按提示改正；改不了就如实告诉用户。
用户的文件路径都相对于当前目录，原样传给脚本即可。"""

CLOSING = "（系统提示）工具调用次数已用完。请只根据上面已经拿到的信息回答用户，没做完的部分明确说明。"


def _spec(name, description, properties):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": [k for k in properties if k != "args"]}}}


_SKILL = {"type": "string", "description": "skill 的名字"}
TOOL_SPECS = [
    _spec("load_skill", "加载一个 skill 的完整说明。任务符合某个 skill 的描述时，第一步先调用它。", {"skill": _SKILL}),
    _spec("read_skill_file", "读取 skill 附带的参考文件。要先加载该 skill。",
          {"skill": _SKILL, "path": {"type": "string", "description": "相对 skill 目录的路径，如 references/x.md"}}),
    _spec("run_skill_script", "运行 skill 附带的 Python 脚本，返回它的输出。要先加载该 skill。",
          {"skill": _SKILL, "path": {"type": "string", "description": "相对 skill 目录的路径，如 scripts/x.py"},
           "args": {"type": "array", "items": {"type": "string"}, "description": "命令行参数，每个参数是一个元素"}}),
]


@dataclass
class Skill:
    name: str
    description: str
    body: str
    root: Path

    def files(self):
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*")
                      if p.is_file() and p.name != "SKILL.md" and "__pycache__" not in p.parts)


def parse_skill(path):
    """解析 SKILL.md。只支持单行的 `key: value`，够用且不必引入 YAML 依赖。"""
    text = path.read_text(encoding="utf-8")
    parts = text.split("---\n", 2)
    if len(parts) != 3 or parts[0].strip():
        raise ValueError(f"{path}：开头缺少用 --- 包起来的 frontmatter")
    meta = {k.strip(): v.strip().strip("\"'") for k, sep, v in
            (line.partition(":") for line in parts[1].splitlines()) if sep}
    for key in ("name", "description"):
        if not meta.get(key):
            raise ValueError(f"{path}：frontmatter 缺少 {key}")
    if meta["name"] != path.parent.name:
        raise ValueError(f"{path}：name 是 {meta['name']!r}，应与目录名 {path.parent.name!r} 一致")
    return Skill(meta["name"], meta["description"], parts[2].strip(), path.parent.resolve())


def discover(skills_dir):
    return {s.name: s for s in map(parse_skill, sorted(Path(skills_dir).glob("*/SKILL.md")))}


class ToolError(Exception):
    """消息直接给模型看：说明哪里错了、下一步怎么办。"""


class SkillTools:
    def __init__(self, skills, timeout=60, max_chars=8000):
        self.skills, self.timeout, self.max_chars = skills, timeout, max_chars
        self.loaded = set()

    def dispatch(self, name, raw_args):
        """执行一次工具调用，返回 (是否成功, 给模型看的文字)。不抛异常，失败也要让模型看到。"""
        handler = {"load_skill": self.load_skill, "read_skill_file": self.read_skill_file,
                   "run_skill_script": self.run_skill_script}.get(name)
        try:
            if handler is None:
                raise ToolError(f"没有名为 {name!r} 的工具")
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError as e:
                raise ToolError(f"参数不是合法 JSON：{e.msg}") from None
            try:
                text = handler(**args)
            except TypeError:
                raise ToolError(f"参数不对，请按 {name} 的参数说明重新调用") from None
            return True, text if len(text) <= self.max_chars else text[:self.max_chars] + "\n……（输出太长，已截断）"
        except ToolError as e:
            return False, f"【失败】{e}"
        except Exception as e:   # 兜底：意外情况也不能打断循环
            return False, f"【失败】工具内部异常：{type(e).__name__}: {e}"

    def load_skill(self, skill):
        if skill not in self.skills:
            raise ToolError(f"没有名为 {skill!r} 的 skill，可用的有：{'、'.join(self.skills) or '（无）'}")
        self.loaded.add(skill)
        s = self.skills[skill]
        return f"【skill：{s.name}】\n{s.body}\n\n附带文件：{'、'.join(s.files()) or '（无）'}"

    def _resolve(self, skill, path):
        """只允许访问已加载 skill 自己目录里的文件；resolve 之后再比较，.. 和符号链接都绕不过去。"""
        if skill not in self.loaded:
            raise ToolError(f"还没有加载 {skill!r}，请先调用 load_skill")
        root = self.skills[skill].root
        target = (root / path).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise ToolError(f"{skill} 里没有 {path!r}，附带文件有：{'、'.join(self.skills[skill].files())}")
        return target

    def read_skill_file(self, skill, path):
        return self._resolve(skill, path).read_text(encoding="utf-8")

    def run_skill_script(self, skill, path, args=()):
        script = self._resolve(skill, path)
        if script.suffix != ".py" or script.parent != self.skills[skill].root / "scripts":
            raise ToolError("只能运行 scripts/ 目录下的 .py 脚本")
        if not isinstance(args, (list, tuple)):
            raise ToolError("args 必须是字符串数组，例如 [\"a.jsonl\", \"--text\", \"content\"]")
        # 不经过 shell，参数不会被当成命令；也不把 API key 传给脚本
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")} | {"PYTHONIOENCODING": "utf-8"}
        try:
            done = subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True,
                                  text=True, encoding="utf-8", timeout=self.timeout, env=env)
        except subprocess.TimeoutExpired:
            raise ToolError(f"脚本运行超过 {self.timeout} 秒，已终止") from None
        if done.returncode:
            raise ToolError(f"脚本退出码 {done.returncode}：{(done.stderr or done.stdout).strip()[-1500:]}")
        return done.stdout.strip() or "（脚本没有输出）"


def run(question, llm, skills, *, max_steps=8, timeout=60, max_chars=8000, emit=print):
    """ReAct 循环，返回轨迹 dict。"""
    tools = SkillTools(skills, timeout, max_chars)
    catalog = "\n".join(f"- {s.name}：{s.description}" for s in skills.values()) or "（无）"
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(catalog=catalog)},
                {"role": "user", "content": question}]
    traj = {"question": question, "model": llm.name, "steps": [], "final_answer": "",
            "tokens": {"prompt": 0, "completion": 0}}

    def ask(specs):
        reply = llm.chat(messages, tools=specs)
        for k in traj["tokens"]:
            traj["tokens"][k] += reply.usage.get(k, 0)
        return reply

    while len(traj["steps"]) < max_steps:
        reply = ask(TOOL_SPECS)
        if not reply.tool_calls:
            traj["final_answer"] = reply.content
            return traj
        calls = reply.tool_calls[:max_steps - len(traj["steps"])]
        messages.append({"role": "assistant", "content": reply.content, "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in calls]})
        for c in calls:
            ok, text = tools.dispatch(c["name"], c["arguments"])
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": text})
            traj["steps"].append({"tool": c["name"], "args": c["arguments"], "ok": ok, "observation": text})
            emit(f"[{len(traj['steps'])}] {'✓' if ok else '✗'} {c['name']} {c['arguments']}")
    messages.append({"role": "user", "content": CLOSING})
    traj["final_answer"] = ask(None).content
    return traj
