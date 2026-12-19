"""离线自检：不联网、不需要 API key。

  python -m unittest -v test_core.py

覆盖：必应结果解析、网页正文提取与解码、内网地址拦截、工具返回消息（成功 / 无结果 / 失败 / 分段）、
ReAct 循环（正常结束、坏 JSON 参数、步数用尽强制收尾、多轮历史）。
"""

import json
import unittest
from unittest import mock

import web
from agent import run_agent
from llm import Reply
from tools import Registry

CFG = {"search": {"providers": ["bing"], "num_results": 3, "timeout_seconds": 5},
       "fetch": {"chunk_chars": 100, "max_bytes": 100000, "timeout_seconds": 5}}

BING_PAGE = """<html><body><ol id="b_results">
<li class="b_algo" data-id><div class="b_tpcn"><a class="tilk" href="https://a.com/">a.com</a></div>
<h2><a target="_blank" href="https://a.com/news/1" h="ID=SERP,1"><strong>DeepSeek</strong> 发布 V4.1</a></h2>
<div class="b_caption"><p class="b_lineclamp2">4 天之前&ensp;&#0183;&ensp;DeepSeek 发布了新模型 &amp; 更新 API
<a class="b_algoReadMore" href="https://a.com/news/1">阅读更多</a></p></div></li>
<li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&amp;&amp;p=x&amp;u=a1aHR0cHM6Ly9iLm9yZy9wYWdl&amp;ntb=1">第二条</a></h2>
<div class="b_caption"><p>2026年11月1日 · 第二条摘要</p></div></li>
<li class="b_algo"><h2><a href="https://a.com/news/1">重复链接</a></h2><p>重复</p></li>
</ol></body></html>"""

ARTICLE = """<html><head><meta charset="gbk"><title> 测试 文章 </title>
<script>var x = "不应出现";</script><style>.a{}</style></head><body>
<nav><a>首页</a><a>导航不应出现</a></nav>
<div>首页</div><div>新闻</div><div>体育</div><div>财经</div><div>娱乐</div><div>科技</div>
<h1>正文标题</h1><p>第一段&nbsp;内容，包含 <b>加粗</b> 文字。</p><p>第一段&nbsp;内容，包含 <b>加粗</b> 文字。</p>
<table><tr><td>模型</td><td>价格</td></tr></table>
<footer>版权所有 不应出现</footer></body></html>"""


def fake_response(text, ctype="text/html", charset=None, encoding="utf-8", url="https://a.com/p"):
    return web.Response(url, ctype, charset, text.encode(encoding), False)


class BingParseTest(unittest.TestCase):
    def test_parse(self):
        rs = web.parse_bing(BING_PAGE)
        self.assertEqual(len(rs), 2)                              # 重复链接被去掉
        self.assertEqual(rs[0].title, "DeepSeek 发布 V4.1")
        self.assertEqual(rs[0].url, "https://a.com/news/1")
        self.assertEqual(rs[0].snippet, "4 天之前 · DeepSeek 发布了新模型 & 更新 API")   # 去掉「阅读更多」，实体已解码
        self.assertEqual(rs[1].url, "https://b.org/page")         # bing.com/ck/a 跳转链接被还原

    def test_search_falls_through_on_empty(self):
        with mock.patch.dict(web.PROVIDERS, {"bing": ("必应", lambda q, n, t: [])}):
            self.assertEqual(web.search("x", ["bing"], 3, 5), ("必应", []))

    def test_search_all_failed(self):
        def boom(q, n, t):
            raise web.WebError("timeout", "5 秒内没有响应")
        with mock.patch.dict(web.PROVIDERS, {"bing": ("必应", boom)}):
            with self.assertRaises(web.WebError) as cm:
                web.search("x", ["bing", "tavily"], 3, 5)       # 没有 TAVILY_API_KEY 时跳过 Tavily
        self.assertEqual(cm.exception.kind, "timeout")


class ExtractTest(unittest.TestCase):
    def test_extract(self):
        title, text = web.extract_text(ARTICLE)
        self.assertEqual(title, "测试 文章")
        for bad in ("不应出现", "首页", "体育"):                   # 脚本、导航、页脚、无 <nav> 的菜单都去掉
            self.assertNotIn(bad, text)
        self.assertIn("正文标题", text)
        self.assertEqual(text.count("第一段 内容，包含 加粗 文字。"), 1)   # 相邻重复行合并
        self.assertIn("模型 | 价格", text)

    def test_decode_gbk_from_meta(self):
        resp = fake_response(ARTICLE, encoding="gbk")
        self.assertIn("正文标题", web.decode(resp))

    def test_unclosed_skip_tag(self):
        _, text = web.extract_text("<p>前</p><nav><p>菜单</p></div><p>不应被吞掉？</p>")
        self.assertIn("前", text)


class SafetyTest(unittest.TestCase):
    def test_blocked(self):
        for url in ("file:///etc/passwd", "ftp://a.com/x", "http://127.0.0.1:8080/", "http://10.0.0.1/",
                    "http://[::1]/", "http://169.254.169.254/latest/meta-data/", "http:///x"):
            with self.assertRaises(web.WebError, msg=url) as cm:
                web.check_public_url(url)
            self.assertEqual(cm.exception.kind, "param_error")

    def tearDown(self):
        web._fake_ip_active = None

    def test_fake_ip_only_when_active(self):
        fake = [(2, 1, 6, "", ("198.18.0.12", 443))]
        real = [(2, 1, 6, "", ("204.79.197.200", 443))]
        with mock.patch("socket.getaddrinfo", return_value=fake):
            web._fake_ip_active = None
            web.check_public_url("https://example.com/")          # 探测域名也落在 198.18 段 → fake-ip 模式，放行
            with self.assertRaises(web.WebError):
                web.check_public_url("http://198.18.0.12/")       # 直接写 IP 不放行
        web._fake_ip_active = None
        with mock.patch("socket.getaddrinfo", side_effect=[fake, real]):
            with self.assertRaises(web.WebError):                 # 不在 fake-ip 模式：198.18 段按内网处理
                web.check_public_url("https://example.com/")

    def test_peer_check_after_connect(self):
        conn = mock.Mock(_tunnel_host=None, host="rebind.example")
        conn.sock.getpeername.return_value = ("127.0.0.1", 80)  # 预检时是公网 IP，连接时被重绑定到本机
        with mock.patch("urllib.request.getproxies", return_value={}):
            with self.assertRaises(web.WebError):
                web._peer_check(conn)
            conn.sock.getpeername.return_value = ("204.79.197.200", 443)
            web._peer_check(conn)
        # 设置了代理、但这条连接是直连（被 no_proxy 排除）：仍然要检查对端
        conn.sock.getpeername.return_value = ("127.0.0.1", 80)
        with mock.patch("urllib.request.getproxies", return_value={"http": "http://127.0.0.1:7890"}):
            with self.assertRaises(web.WebError):
                web._peer_check(conn)
            proxied = mock.Mock(_tunnel_host=None, host="127.0.0.1")   # 普通 HTTP 经代理：连接目标就是代理
            proxied.sock.getpeername.return_value = ("127.0.0.1", 7890)
            web._peer_check(proxied)
            tunneled = mock.Mock(_tunnel_host="a.com", host="127.0.0.1")   # HTTPS 经代理隧道
            web._peer_check(tunneled)

    def test_strip_controls(self):
        self.assertEqual(web.strip_controls("a\x1b[2J\x07b\n\tc\x9b"), "a[2Jb\n\tc")   # 去掉 ESC 后剩下的只是普通字符
        _, text = web.extract_text("<p>正常\x1b]0;evil\x07文字</p>")
        self.assertEqual(web.strip_controls(text), "正常]0;evil文字")


class ToolMessageTest(unittest.TestCase):
    def setUp(self):
        self.reg = Registry(CFG)
        self.reg.allow_urls_in("看看 https://a.com/p 和 https://a.com/spa、https://a.com/x.pdf")

    def test_search_ok(self):
        rs = [web.SearchResult("标题", "https://a.com/1", "2026年12月1日 · 摘要")]
        with mock.patch("web.search", return_value=("必应", rs)):
            res = self.reg.dispatch("web_search", {"query": "测试"})
        self.assertTrue(res["ok"])
        self.assertIsNone(res["error_type"])
        self.assertIn("[1] 标题", res["content"])
        self.assertIn("链接：https://a.com/1", res["content"])
        self.assertIn("fetch_page", res["content"])

    def test_irrelevant_results_warned(self):
        junk = [web.SearchResult("2026年日历", "https://a.com/1", "2026年共365天")]
        good = [web.SearchResult("2026年诺贝尔物理学奖揭晓", "https://a.com/2", "授予…")]
        with mock.patch("web.search", return_value=("必应", junk)):
            res = self.reg.dispatch("web_search", {"query": "2026 诺贝尔物理学奖 得主"})
        self.assertIn("很可能与问题无关", res["content"])
        with mock.patch("web.search", return_value=("必应", good)):
            res = self.reg.dispatch("web_search", {"query": "诺贝尔物理学奖 2026"})
        self.assertNotIn("很可能与问题无关", res["content"])

    def test_fetch_allowlist(self):
        reg = Registry(CFG)
        with mock.patch("web.http_request", return_value=fake_response("<p>" + "字" * 80 + "</p>")) as get:
            res = reg.dispatch("fetch_page", {"url": "https://evil.com/?q=用户的隐私"})
            self.assertEqual(res["error_type"], "param_error")
            self.assertIn("没有出现在搜索结果或用户消息里", res["content"])
            self.assertEqual(get.call_count, 0)                   # 被拒绝的链接根本不发请求
            rs = [web.SearchResult("t", "https://news.com/a/1/", "s")]
            with mock.patch("web.search", return_value=("必应", rs)):
                reg.dispatch("web_search", {"query": "x"})
            res = reg.dispatch("fetch_page", {"url": "https://news.com/a/1#top"})   # 搜索结果里的链接，忽略锚点和结尾 /
            self.assertIsNone(res["error_type"])

    def test_search_empty_and_fail(self):
        with mock.patch("web.search", return_value=("必应", [])):
            res = self.reg.dispatch("web_search", {"query": "测试"})
        self.assertEqual(res["error_type"], "empty")
        self.assertIn("不要自己编", res["content"])
        with mock.patch("web.search", side_effect=web.WebError("exec_error", "必应要求人机验证")):
            res = self.reg.dispatch("web_search", {"query": "测试"})
        self.assertFalse(res["ok"])
        self.assertIn("不要原样重试", res["content"])

    def test_param_errors(self):
        cases = [("no_such_tool", {}), ("web_search", {}), ("web_search", {"query": "a", "n": 3}),
                 ("web_search", "字符串"), ("web_search", {"query": "长" * 201}),
                 ("fetch_page", {"url": "a.com"}), ("fetch_page", {"url": "https://a.com", "start": -1}),
                 ("fetch_page", {"url": "https://a.com", "start": "x"})]
        for name, args in cases:
            res = self.reg.dispatch(name, args)
            self.assertEqual(res["error_type"], "param_error", msg=(name, args))
            self.assertFalse(res["ok"])

    def test_fetch_paging_and_cache(self):
        body = "<title>T</title>" + "".join(f"<p>{'字' * 30}{i}</p>" for i in range(10))
        with mock.patch("web.http_request", return_value=fake_response(body)) as get:
            first = self.reg.dispatch("fetch_page", {"url": "https://a.com/p"})
            second = self.reg.dispatch("fetch_page", {"url": "https://a.com/p", "start": 100})
            past_end = self.reg.dispatch("fetch_page", {"url": "https://a.com/p", "start": 10000})
        self.assertEqual(get.call_count, 1)                       # 同一页分段读不重复下载
        self.assertIn("第 0–100 字", first["content"])
        self.assertIn("start=100", first["content"])
        self.assertIn("第 100–200 字", second["content"])
        self.assertEqual(past_end["error_type"], "param_error")

    def test_fetch_empty_and_binary(self):
        with mock.patch("web.http_request", return_value=fake_response("<div id=app></div><script>x</script>")):
            res = self.reg.dispatch("fetch_page", {"url": "https://a.com/spa"})
        self.assertEqual(res["error_type"], "empty")
        self.assertIn("JavaScript", res["content"])
        with mock.patch("web.http_request", return_value=fake_response("%PDF", ctype="application/pdf")):
            res = self.reg.dispatch("fetch_page", {"url": "https://a.com/x.pdf"})
        self.assertEqual(res["error_type"], "exec_error")

    def test_unexpected_exception_is_contained(self):
        with mock.patch("web.search", side_effect=ValueError("怪页面")):
            res = self.reg.dispatch("web_search", {"query": "x"})
        self.assertEqual(res["error_type"], "exec_error")


class FakeLLM:
    """按顺序吐出预设回复，并记录每次收到的消息。"""

    name = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, tools=None):
        self.seen.append({"messages": [dict(m) for m in messages], "tools": tools})
        return self.replies.pop(0)


def call(name, args, i=0):
    raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return {"id": f"c{i}", "name": name, "arguments": raw}


class StubRegistry:
    def __init__(self):
        self.calls = []

    def specs(self):
        return [{"type": "function", "function": {"name": "web_search"}}]

    def allow_urls_in(self, text):
        pass

    def dispatch(self, name, args):
        self.calls.append((name, args))
        return {"ok": True, "content": f"结果:{args}", "error_type": None, "latency_ms": 1.0, "data": None}


class AgentLoopTest(unittest.TestCase):
    def test_search_then_answer(self):
        llm = FakeLLM([Reply("", [call("web_search", {"query": "a"}, 0), call("web_search", {"query": "b"}, 1)]),
                       Reply("答案 [1]")])
        reg = StubRegistry()
        traj = run_agent("问题", llm, reg, max_steps=5)
        self.assertEqual(traj["final_answer"], "答案 [1]")
        self.assertEqual(len(traj["steps"]), 2)
        msgs = llm.seen[1]["messages"]
        self.assertEqual(msgs[-3]["role"], "assistant")          # assistant(tool_calls) 后紧跟两条 tool
        self.assertEqual([m["tool_call_id"] for m in msgs[-2:]], ["c0", "c1"])
        self.assertIn("北京时间", msgs[0]["content"])

    def test_bad_json_args(self):
        llm = FakeLLM([Reply("", [call("web_search", "{query:")]), Reply("好的")])
        reg = StubRegistry()
        traj = run_agent("问题", llm, reg)
        self.assertEqual(traj["steps"][0]["error_type"], "param_error")
        self.assertEqual(reg.calls, [])

    def test_step_limit_forces_summary(self):
        llm = FakeLLM([Reply("", [call("web_search", {"query": str(i)}, i)]) for i in range(2)] + [Reply("收尾")])
        traj = run_agent("问题", llm, StubRegistry(), max_steps=2)
        self.assertTrue(traj["forced_summary"])
        self.assertEqual(traj["final_answer"], "收尾")
        self.assertIsNone(llm.seen[-1]["tools"])                  # 收尾那次不带工具

    def test_extra_calls_beyond_limit_dropped(self):
        many = [call("web_search", {"query": str(i)}, i) for i in range(3)]
        llm = FakeLLM([Reply("", many), Reply("收尾")])
        traj = run_agent("问题", llm, StubRegistry(), max_steps=2)
        self.assertEqual(len(traj["steps"]), 2)
        assistant = [m for m in llm.seen[-1]["messages"] if m.get("tool_calls")][0]
        self.assertEqual(len(assistant["tool_calls"]), 2)         # 没执行的调用不回填，消息序列合法

    def test_history_and_no_tools(self):
        llm = FakeLLM([Reply("直接回答")])
        history = [{"role": "user", "content": "上一问"}, {"role": "assistant", "content": "上一答"}]
        traj = run_agent("追问", llm, StubRegistry(), history=history, tools_enabled=False)
        msgs = llm.seen[0]["messages"]
        self.assertEqual([m["content"] for m in msgs[1:]], ["上一问", "上一答", "追问"])
        self.assertIsNone(llm.seen[0]["tools"])
        self.assertEqual(traj["steps"], [])


if __name__ == "__main__":
    unittest.main()
