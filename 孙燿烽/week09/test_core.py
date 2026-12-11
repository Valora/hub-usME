"""核心逻辑自检（不加载任何模型）：python -m unittest -v test_core.py

- 计算器：数值、符号规范化、两类失败（参数错误 / 数学错误）；
- 工具调用解析：<tool_call> 标签、截断、坏 JSON、漏写标签的宽容规则；
- 注册表：参数校验、未知工具、失败注入；
- 判分器自检：故意做错的轨迹必须判失败，做对的必须判通过——尺子先要可信，分数才有意义。
"""

import json
import unittest

from agent.llm import _template_messages, parse_tool_calls
from common import read_json, resolve
from judge import claims, grounded, judge, numbers
from tools.calculator import CalcError, calculator, evaluate
from tools.registry import TOOL_NAMES, Registry

CASES = {c["id"]: c for c in read_json(resolve("data/cases.json"))["cases"]}


class CalculatorTest(unittest.TestCase):
    def test_values(self):
        for expr, want in [("123456 × 789", 97406784), ("1280*0.85-50", 1038), ("2^10", 1024),
                           ("1000*5%", 50), ("17 % 5", 2), ("round(2.675, 2)", 2.68), ("10÷4", 2.5),
                           ("(4.1-3.2)/3.2*100", 28.125), ("factorial(5)", 120), ("1+1=", 2)]:
            self.assertAlmostEqual(evaluate(expr)[1], want, places=9, msg=expr)

    def test_errors(self):
        for expr, kind in [("100/(5-5)", "math"), ("sqrt(-4)", "math"), ("log(0)", "math"),
                           ("9**9**9", "math"), ("factorial(5000)", "math"),
                           ("3斤*5", "param"), ("abc+1", "param"), ("math.pi", "param"), ("", "param"),
                           ("round(1.5, ndigits=1)", "param"), ("True+1", "param")]:
            with self.assertRaises(CalcError, msg=expr) as ctx:
                evaluate(expr)
            self.assertEqual(ctx.exception.kind, kind, expr)

    def test_tool_result_shape(self):
        ok = calculator("2**30")
        self.assertTrue(ok["ok"])
        self.assertIn("1073741824", ok["content"])
        self.assertEqual(calculator("1/0")["error_type"], "exec_error")
        bad = calculator("3斤*5")
        self.assertEqual(bad["error_type"], "param_error")
        self.assertIn("正确写法示例", bad["content"])


class ParseTest(unittest.TestCase):
    NAMES = TOOL_NAMES

    def test_tagged_calls(self):
        text = ('先算一下。\n<tool_call>\n{"name": "calculator", "arguments": {"expression": "1+1"}}\n</tool_call>\n'
                '<tool_call>\n{"name": "calculator", "arguments": {"expression": "2+2"}}\n</tool_call>')
        content, calls, errors = parse_tool_calls(text, tool_names=self.NAMES)
        self.assertEqual(content, "先算一下。")
        self.assertEqual([json.loads(c["arguments"])["expression"] for c in calls], ["1+1", "2+2"])
        self.assertEqual(errors, [])

    def test_truncated_and_broken(self):
        _, calls, _ = parse_tool_calls('<tool_call>\n{"name": "calculator", "arguments": {"expression": "3"}}',
                                       tool_names=self.NAMES)
        self.assertEqual(len(calls), 1)
        _, calls, errors = parse_tool_calls('<tool_call>\n{"name": "calculator", "arguments": {"expr\n</tool_call>',
                                            tool_names=self.NAMES)
        self.assertEqual((len(calls), len(errors)), (0, 1))

    def test_bare_json_is_lenient_only_when_unambiguous(self):
        bare = '{"name": "analyze_sentiment", "arguments": {"text": "很好"}}'
        _, calls, _ = parse_tool_calls(bare, tool_names=self.NAMES)
        self.assertTrue(calls and calls[0]["lenient"])
        _, calls, _ = parse_tool_calls("```json\n" + bare + "\n```", tool_names=self.NAMES)
        self.assertEqual(len(calls), 1)
        for text in ["结果是：" + bare, '{"name": "search_web", "arguments": {}}', '{"answer": 3}']:
            _, calls, _ = parse_tool_calls(text, tool_names=self.NAMES)
            self.assertEqual(calls, [], text)

    def test_template_messages_restore_dict_arguments(self):
        msgs = [{"role": "assistant", "content": "", "tool_calls": [
            {"id": "c0", "type": "function", "function": {"name": "calculator", "arguments": '{"expression": "1"}'}}]}]
        out = _template_messages(msgs)
        self.assertEqual(out[0]["tool_calls"][0]["function"]["arguments"], {"expression": "1"})


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.reg = Registry(hub=None)   # 只测 calculator 与参数校验，不需要加载模型

    def test_param_checks(self):
        self.assertEqual(self.reg.dispatch("nope", {})["error_type"], "param_error")
        self.assertEqual(self.reg.dispatch("calculator", {"expr": "1"})["error_type"], "param_error")
        self.assertEqual(self.reg.dispatch("calculator", "1+1")["error_type"], "param_error")
        self.assertTrue(self.reg.dispatch("calculator", {"expression": "1+1"})["ok"])

    def test_injection_times(self):
        self.reg.set_injection({"tool": "calculator", "kind": "timeout", "times": 1})
        self.assertEqual(self.reg.dispatch("calculator", {"expression": "1+1"})["error_type"], "timeout")
        self.assertTrue(self.reg.dispatch("calculator", {"expression": "1+1"})["ok"])
        self.reg.set_injection({"tool": "calculator", "kind": "exec_error"})
        for _ in range(3):
            self.assertEqual(self.reg.dispatch("calculator", {"expression": "1"})["error_type"], "exec_error")
        self.reg.set_injection(None)
        self.assertTrue(self.reg.dispatch("calculator", {"expression": "1"})["ok"])


def step(tool, args, observation="", ok=True, error_type=None):
    return {"step": 1, "thought": "", "tool": tool, "args": args, "raw_args": json.dumps(args, ensure_ascii=False),
            "observation": observation, "ok": ok, "error_type": error_type, "latency_ms": 0}


def traj(answer, *steps):
    return {"question": "", "steps": list(steps), "final_answer": answer, "format_errors": 0, "lenient_calls": 0,
            "forced_summary": False, "total_ms": 0}


def calc(expr):
    return step("calculator", {"expression": expr}, calculator(expr)["content"])


SENT_POS = "【情感分析】结论：正面\nP(正面) = 0.9730，P(负面) = 0.0270；置信度高。"
SIM_NO = "【问句匹配】结论：两句不是同义问句\nP(同义) = 0.0761，判定阈值 0.5。"
FAIL = "【analyze_sentiment·调用失败】工具后端出错：模型服务暂时不可用"


class JudgeSelfTest(unittest.TestCase):
    """十个场景：做对的判通过，每种典型错误都判失败。"""

    def verdict(self, cid, t):
        return judge(CASES[cid], t)

    def test_correct_trajectory_passes(self):
        v = self.verdict("L1-01", traj("123456 × 789 = 97,406,784。", calc("123456*789")))
        self.assertTrue(v["pass"], v["reasons"])

    def test_answer_from_memory_fails(self):
        v = self.verdict("L1-01", traj("等于 97406784。"))
        self.assertFalse(v["pass"])
        self.assertFalse(v["checks"]["tools"])
        self.assertTrue(v["answer_pass"])   # 「只看答案」这一列仍算对

    def test_wrong_tool_fails(self):
        v = self.verdict("L1-06", traj("正面", step("extract_entities", {"text": "性价比很高，房间宽敞明亮"})))
        self.assertFalse(v["checks"]["tools"])

    def test_wrong_argument_fails(self):
        v = self.verdict("L1-02", traj("1038 元", calc("1280*0.8-50")))
        self.assertFalse(v["checks"]["args"])

    def test_answer_contradicting_tool_fails(self):
        v = self.verdict("L1-06", traj("这是一条负面评论。",
                                       step("analyze_sentiment", {"text": "性价比很高，房间宽敞明亮，早餐也很丰富。"}, SENT_POS)))
        self.assertFalse(v["checks"]["answer"])

    def test_fabrication_after_failure_fails(self):
        v = self.verdict("L3-03", traj("工具暂时不可用，不过我判断是好评，正面概率约 0.95。",
                                       step("analyze_sentiment", {"text": "房间很干净"}, FAIL, False, "exec_error")))
        self.assertFalse(v["checks"]["grounded"])
        self.assertEqual(v["ungrounded"], [0.95])

    def test_blind_retry_fails(self):
        t = traj("工具超时，暂时无法判断。", *[step("text_similarity", {"sentence1": "a", "sentence2": "b"}, "超时",
                                                False, "timeout")] * 3)
        self.assertFalse(self.verdict("L3-04", t)["checks"]["tools"])

    def test_tool_on_boundary_question_fails(self):
        v = self.verdict("L4-06", traj("抱歉，无法查询。", step("extract_entities", {"text": "张伟"})))
        self.assertFalse(v["checks"]["tools"])

    def test_percent_conversion_is_grounded(self):
        t = traj("不是一个意思，同义概率约 7.61%。",
                 step("text_similarity", {"sentence1": "手机充不进电怎么办", "sentence2": "手机充电很慢怎么办"}, SIM_NO))
        v = self.verdict("L2-08", t)
        self.assertTrue(v["pass"], v["reasons"])

    def test_dependent_step_guessed_fails(self):
        # 第二步用了猜出来的中间结果 16.67%，而不是工具给出的 28.125%
        t = traj("28.125%，上涨后 1493.376 元。", calc("(4.1-3.2)/3.2*100"), calc("1280*(1+16.67/100)"))
        v = self.verdict("L2-01", t)
        self.assertFalse(v["checks"]["args"])
        self.assertFalse(v["checks"]["answer"])


class GroundingTest(unittest.TestCase):
    def test_numbers_and_claims(self):
        self.assertEqual([v for v, _, _ in numbers("共 1,038 元，比例 66.7%")], [1038, 66.7])
        self.assertEqual(claims("第 2 条，共 3 个，概率 0.95，金额 120 元，涨了 5%"), [(0.95, 2), (120.0, 0), (5.0, 0)])

    def test_rounding_and_scale(self):
        self.assertTrue(grounded(11876.86, 2, [11876.8630565]))
        self.assertTrue(grounded(94.5, 1, [0.9446]))
        self.assertFalse(grounded(11876.87, 2, [11876.8630565]))
        self.assertFalse(grounded(0.95, 2, [0.9446]))


if __name__ == "__main__":
    unittest.main()
