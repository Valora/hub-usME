"""安全计算器：把表达式解析成语法树，只对白名单里的节点逐个求值，从不调用 eval。

为什么不用 eval：参数是模型生成的字符串，eval 等于让模型在本进程里执行任意代码
（`__import__('os').system(...)`）。即使模型本身无恶意，用户问题里也可能带着这类文本。

为什么还要限制大小：`9**9**9` 这种表达式语法完全合法，但算出来要几亿位、会卡死进程。
所以乘方在计算前先估算结果位数，阶乘限制输入，每一步结果都检查是否越界。
"""

import ast
import math
import re
import unicodedata
from decimal import ROUND_HALF_UP, Decimal

from .messages import fail_block, ok_block, param_block, result

MAX_CHARS = 300
MAX_INT_BITS = 4096        # 整数结果最多约 1233 位十进制
MAX_FACTORIAL = 1000
EXACT_DIGITS = 30          # 不超过 30 位的整数原样输出，更长的改用科学计数法

EXAMPLE = "(4.1-3.2)/3.2*100、1280*0.85-50、sqrt(2)*pi、2**30、round(10/3, 2)"


class CalcError(Exception):
    """kind ∈ param（写法不对，改参数能修好）/ math（数学上无定义或结果越界）。"""

    def __init__(self, kind, reason):
        super().__init__(reason)
        self.kind, self.reason = kind, reason


def _round_half_up(x, ndigits=0):
    """四舍五入。Python 自带 round 是银行家舍入且受二进制误差影响：round(2.675, 2) == 2.67。"""
    if not isinstance(ndigits, int):
        raise CalcError("param", "round 的第二个参数（保留位数）必须是整数")
    if abs(ndigits) > 15:
        raise CalcError("param", "round 的保留位数应在 -15 到 15 之间")
    q = Decimal(repr(x)).quantize(Decimal(1).scaleb(-ndigits), rounding=ROUND_HALF_UP)
    return int(q) if ndigits <= 0 else float(q)


def _factorial(n):
    if isinstance(n, float) and n.is_integer():
        n = int(n)
    if not isinstance(n, int) or n < 0:
        raise CalcError("math", "阶乘只对非负整数有定义")
    if n > MAX_FACTORIAL:
        raise CalcError("math", f"阶乘的输入不能超过 {MAX_FACTORIAL}")
    return math.factorial(n)


# 名称 → (函数, 最少参数, 最多参数；None 表示不限)
FUNCTIONS = {
    "sqrt": (math.sqrt, 1, 1),
    "abs": (abs, 1, 1),
    "round": (_round_half_up, 1, 2),
    "log": (math.log, 1, 2),       # log(x) 自然对数；log(x, 底数)
    "ln": (math.log, 1, 1),
    "log10": (math.log10, 1, 1),
    "log2": (math.log2, 1, 1),
    "exp": (math.exp, 1, 1),
    "sin": (math.sin, 1, 1),       # 三角函数用弧度
    "cos": (math.cos, 1, 1),
    "tan": (math.tan, 1, 1),
    "floor": (math.floor, 1, 1),
    "ceil": (math.ceil, 1, 1),
    "factorial": (_factorial, 1, 1),
    "min": (min, 1, None),
    "max": (max, 1, None),
}
CONSTANTS = {"pi": math.pi, "e": math.e}
SUPPORTED = ("运算符 + - * / // % **，括号；函数 " + " ".join(FUNCTIONS)
             + "；常量 pi e；三角函数用弧度")


def _check(value):
    if isinstance(value, complex):
        raise CalcError("math", "负数的非整数次幂在实数范围内无定义")
    if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
        raise CalcError("math", "结果超出浮点数范围（约 1.8e308）")
    if isinstance(value, int) and value.bit_length() > MAX_INT_BITS:
        raise CalcError("math", f"整数结果超过 {MAX_INT_BITS} 位二进制（约 1233 位十进制）")
    return value


def _power(base, exp):
    if base == 0 and exp < 0:
        raise ZeroDivisionError
    if isinstance(base, int) and isinstance(exp, int):
        # 先估算位数再计算：9**387420489 一旦真算就会卡住
        if exp > 0 and abs(base) > 1 and exp * math.log2(abs(base)) > MAX_INT_BITS:
            raise CalcError("math", f"乘方结果过大（超过 {MAX_INT_BITS} 位二进制）")
        return base ** exp
    if base < 0 and not float(exp).is_integer():
        raise CalcError("math", "负数的非整数次幂在实数范围内无定义")
    return math.pow(base, exp)   # 溢出时抛 OverflowError，由 evaluate 统一转成失败消息


def _binop(op, left, right):
    if isinstance(op, ast.Add):
        return left + right
    if isinstance(op, ast.Sub):
        return left - right
    if isinstance(op, ast.Mult):
        return left * right
    if isinstance(op, ast.Div):
        return left / right
    if isinstance(op, ast.FloorDiv):
        return left // right
    if isinstance(op, ast.Mod):
        return left % right
    if isinstance(op, ast.Pow):
        return _power(left, right)
    raise CalcError("param", f"不支持的运算符 {type(op).__name__}；支持 {SUPPORTED}")


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if type(node.value) in (int, float):   # 用 type 而非 isinstance：排除 True/False
            return node.value
        raise CalcError("param", f"表达式里只能有数字，不能有 {node.value!r}")
    if isinstance(node, ast.BinOp):
        return _check(_binop(node.op, _eval(node.left), _eval(node.right)))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.Name):
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]
        raise CalcError("param", f"不认识的名称 {node.id!r}；支持 {SUPPORTED}")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            name = getattr(node.func, "id", ast.unparse(node.func))
            raise CalcError("param", f"不支持的函数 {name!r}；支持 {SUPPORTED}")
        if node.keywords:
            raise CalcError("param", "函数参数不能用 名字=值 的写法，只能按位置传")
        fn, lo, hi = FUNCTIONS[node.func.id]
        if len(node.args) < lo or (hi is not None and len(node.args) > hi):
            want = f"{lo}" if lo == hi else f"{lo} 到 {hi if hi is not None else '任意'}"
            raise CalcError("param", f"{node.func.id} 需要 {want} 个参数，收到 {len(node.args)} 个")
        args = [_eval(a) for a in node.args]
        return _check(fn(*args))
    raise CalcError("param", f"不支持的写法 {type(node).__name__}；支持 {SUPPORTED}")


_SYMBOLS = str.maketrans({"×": "*", "✕": "*", "·": "*", "÷": "/", "−": "-", "^": "**"})
# 「数字%」后面不再跟操作数时按百分号理解；「17 % 5」这种后面跟数字的仍是取余
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d.(a-zA-Z_])")
_TRAILING_EQ = re.compile(r"\s*=\s*\??\s*$")


def normalize_expression(expression):
    """全角转半角、常见数学符号转 Python 写法、去掉结尾的「=」。返回 (规范化后的表达式, 说明列表)。"""
    text = unicodedata.normalize("NFKC", expression).strip()
    notes = []
    replaced = text.translate(_SYMBOLS)
    if replaced != text:
        notes.append("× ÷ ^ 等符号已转为 * / **")
    text = _TRAILING_EQ.sub("", replaced)
    percent = _PERCENT.sub(r"(\1/100)", text)
    if percent != text:
        notes.append("数字后的 % 按百分号理解为 /100")
    return percent, notes


def format_number(value):
    if isinstance(value, int):
        digits = len(str(abs(value)))
        if digits <= EXACT_DIGITS:
            return str(value)
        return f"{Decimal(value):.6e}（整数，共 {digits} 位）"
    if value.is_integer() and abs(value) < 1e16:
        return str(int(value))
    return f"{value:.12g}"


def evaluate(expression):
    """纯计算入口：成功返回 (规范化表达式, 数值, 说明)，失败抛 CalcError。"""
    if not isinstance(expression, str) or not expression.strip():
        raise CalcError("param", "表达式为空")
    if len(expression) > MAX_CHARS:
        raise CalcError("param", f"表达式超过 {MAX_CHARS} 个字符，请拆成几步分别计算")
    text, notes = normalize_expression(expression)
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        raise CalcError("param", "不是合法的算式（只能写数字、运算符、括号和支持的函数，不能带单位或汉字）")
    try:
        value = _eval(tree)
    except ZeroDivisionError:
        raise CalcError("math", "出现了除以 0（或对 0 取余），数学上无定义")
    except OverflowError:
        raise CalcError("math", "结果超出浮点数范围（约 1.8e308）")
    except ValueError:
        raise CalcError("math", "超出函数定义域（例如对负数开平方、对 0 或负数取对数），在实数范围内无定义")
    except RecursionError:
        raise CalcError("param", "括号嵌套过深")
    return text, _check(value), notes


def calculator(expression):
    """注册给模型的工具。永不抛异常，失败也返回结构化结果。"""
    try:
        text, value, notes = evaluate(expression)
    except CalcError as e:
        if e.kind == "param":
            content = param_block("calculator", "expression", "只含数字、运算符、括号和支持函数的算式",
                                  expression, example=EXAMPLE)
            content = content.replace("。\n正确写法", f"。原因：{e.reason}。\n正确写法", 1)
            return result(False, content, "param_error")
        content = fail_block("计算器", f"表达式 {expression!r} 无法计算：{e.reason}。",
                             ["不要换一种写法重试同一个算式", "直接告诉用户这个算式无定义或结果过大，并说明原因"])
        return result(False, content, "exec_error")
    shown = format_number(value)
    lines = []
    if notes:
        lines.append(f"已将输入 {expression!r} 规范为 {text!r}（" + "；".join(notes) + "）")
    lines.append("说明：结果由程序按运算优先级计算，浮点数保留 12 位有效数字；回答时直接引用这个结果，"
                 "需要保留几位小数可再调用 round。")
    data = {"expression": text, "value": value if abs(value) < 2 ** 53 else str(value), "display": shown}
    return result(True, ok_block("计算器", f"{text} = {shown}", lines), data=data)
