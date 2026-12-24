"""离线自检：不联网、不需要 API key。python -m unittest -v test_core.py"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness import SkillTools, discover, parse_skill, run
from llm import Reply

ROOT = Path(__file__).resolve().parent
SKILLS = discover(ROOT / "skills")
TRAIN, TEST = str(ROOT / "data/demo_train.jsonl"), str(ROOT / "data/demo_test.jsonl")
SCRIPT = "scripts/check_dataset.py"


def call(name, **args):
    return {"id": f"c_{name}", "name": name, "arguments": json.dumps(args, ensure_ascii=False)}


class ScriptedLLM:
    """按剧本回复的假模型，并记录每次收到的消息。"""
    name = "scripted"

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools=None):
        self.seen.append((json.loads(json.dumps(messages)), tools))
        return self.replies.pop(0)


class DiscoverTest(unittest.TestCase):
    def test_discover(self):
        s = SKILLS["dataset-check"]
        self.assertEqual(s.files(), ["references/fix-guide.md", SCRIPT])
        self.assertTrue(s.body.startswith("# 文本数据集体检"))

    def test_bad_frontmatter(self):
        for text in ("没有 frontmatter", "---\nname: demo\n---\n正文", "---\nname: other\ndescription: x\n---\n正文"):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, "demo", "SKILL.md")
                path.parent.mkdir()
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    parse_skill(path)


class ToolsTest(unittest.TestCase):
    def setUp(self):
        self.tools = SkillTools(SKILLS)

    def use(self, name, **args):
        return self.tools.dispatch(name, json.dumps(args))

    def test_must_load_first(self):
        ok, text = self.use("read_skill_file", skill="dataset-check", path="references/fix-guide.md")
        self.assertFalse(ok)
        self.assertIn("load_skill", text)

    def test_path_stays_inside_skill(self):
        self.use("load_skill", skill="dataset-check")
        for path in ("../../config.json", str(ROOT / "config.json"), "references/none.md"):
            self.assertFalse(self.use("read_skill_file", skill="dataset-check", path=path)[0], path)
        self.assertFalse(self.use("run_skill_script", skill="dataset-check", path="references/fix-guide.md")[0])

    def test_errors_become_text(self):
        self.assertFalse(self.use("no_such_tool")[0])
        self.assertFalse(self.use("load_skill", skill="none")[0])
        self.assertFalse(self.use("load_skill", wrong="x")[0])
        self.assertFalse(self.tools.dispatch("load_skill", "{bad json")[0])

    def test_script_gets_no_api_key(self):
        self.use("load_skill", skill="dataset-check")
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-test"}), \
                mock.patch("harness.subprocess.run") as fake:
            fake.return_value = mock.Mock(returncode=0, stdout="ok")
            self.use("run_skill_script", skill="dataset-check", path=SCRIPT)
        self.assertNotIn("DEEPSEEK_API_KEY", fake.call_args.kwargs["env"])

    def test_script_finds_planted_problems(self):
        self.use("load_skill", skill="dataset-check")
        ok, out = self.use("run_skill_script", skill="dataset-check", path=SCRIPT, args=[TRAIN, TEST])
        self.assertTrue(ok, out)
        for expected in ("[BAD_ROW] demo_train.jsonl：解析不了的行 1 行（第 14 行）",
                         "[EMPTY] demo_train.jsonl：文本为空 1 行（第 5 行）",
                         "[NO_LABEL] demo_train.jsonl：缺少标签 1 行（第 19 行）",
                         "同一文本有不同标签 1 组（第 6、13 行）", "重复的多余行 1 行（第 9 行）",
                         "[IMBALANCE]", "相同文本 2 条，占 demo_test.jsonl 不同文本的 33.33%"):
            self.assertIn(expected, out)

    def test_script_clean_file_and_wrong_column(self):
        self.use("load_skill", skill="dataset-check")
        ok, out = self.use("run_skill_script", skill="dataset-check", path=SCRIPT, args=[TEST])
        self.assertTrue(ok and out.endswith("## 发现的问题\n无"), out)
        ok, out = self.use("run_skill_script", skill="dataset-check", path=SCRIPT, args=[TEST, "--text", "foo"])
        self.assertFalse(ok)
        self.assertIn("现有的列：text、label", out)


class LoopTest(unittest.TestCase):
    def test_progressive_loading(self):
        llm = ScriptedLLM(
            Reply("", [call("load_skill", skill="dataset-check")]),
            Reply("", [call("run_skill_script", skill="dataset-check", path=SCRIPT, args=[TRAIN, TEST])]),
            Reply("", [call("read_skill_file", skill="dataset-check", path="references/fix-guide.md")]),
            Reply("结论：修复后再训练"))
        traj = run("检查数据", llm, SKILLS, emit=lambda _: None)
        self.assertEqual(traj["final_answer"], "结论：修复后再训练")
        self.assertTrue(all(s["ok"] for s in traj["steps"]))
        contexts = [json.dumps(messages, ensure_ascii=False) for messages, _ in llm.seen]
        # 描述一开始就在；正文、脚本输出、参考文件各自在被请求之后才进入上下文
        self.assertIn(SKILLS["dataset-check"].description, contexts[0])
        for marker, first in (("# 文本数据集体检", 1), ("[LEAKAGE] demo_train", 2), ("# 修复指南", 3)):
            self.assertEqual([marker in c for c in contexts], [i >= first for i in range(4)], marker)

    def test_direct_answer_and_step_limit(self):
        self.assertEqual(run("你好", ScriptedLLM(Reply("你好！")), SKILLS)["steps"], [])
        load = call("load_skill", skill="dataset-check")
        llm = ScriptedLLM(Reply("", [load, load, load]), Reply("收尾"))
        traj = run("x", llm, SKILLS, max_steps=2, emit=lambda _: None)
        self.assertEqual((len(traj["steps"]), traj["final_answer"]), (2, "收尾"))
        self.assertIsNone(llm.seen[-1][1])                       # 收尾时不再给工具
        self.assertEqual(len(llm.seen[-1][0][2]["tool_calls"]), 2)   # 没执行的调用不回填


if __name__ == "__main__":
    unittest.main()
