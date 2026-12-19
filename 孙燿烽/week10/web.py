"""联网的底层能力：HTTP 请求、必应 / Tavily 搜索、网页正文提取。只用标准库。

这里只负责「拿到数据」，失败一律抛 WebError(kind, reason)；
怎么把结果和失败写成给模型看的文字，在 tools.py 里做。

  python web.py search "DeepSeek 最新模型"       # 不需要 API key，直接看搜索结果
  python web.py fetch https://example.com          # 看网页正文提取效果
"""

import base64
import html
import http.client
import ipaddress
import json
import os
import re
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
HEADERS = {"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"}

# Clash / Surge 等代理的 fake-ip 模式会把所有域名解析到 198.18.0.0/15（基准测试保留段），流量实际走代理出公网。
# 这一段只在「确实处于 fake-ip 模式」时放行，且只放行域名、不放行直接写 IP 的链接；其余非公网地址一律拒绝。
_FAKE_IP = ipaddress.ip_network("198.18.0.0/15")
_FAKE_IP_PROBE = "cn.bing.com"
_fake_ip_active = None

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def strip_controls(text):
    """去掉 C0/C1 控制字符（保留换行和制表符）：网页里的终端转义序列不能原样打印出来，也不该喂给模型。"""
    return _CONTROL.sub("", text)


class WebError(Exception):
    """kind 取 param_error（参数/URL 不合法）、exec_error（对方出错）、timeout。"""

    def __init__(self, kind, reason):
        super().__init__(reason)
        self.kind = kind
        self.reason = reason


# ---------------------------------------------------------------- HTTP


def fake_ip_active():
    """用一个公网域名探测：它被解析到 198.18.0.0/15，说明本机代理处于 fake-ip 模式。结果缓存。"""
    global _fake_ip_active
    if _fake_ip_active is None:
        try:
            addrs = {ipaddress.ip_address(i[4][0].split("%")[0])
                     for i in socket.getaddrinfo(_FAKE_IP_PROBE, 443, proto=socket.IPPROTO_TCP)}
            _fake_ip_active = bool(addrs) and all(a in _FAKE_IP for a in addrs)
        except (socket.gaierror, ValueError):
            _fake_ip_active = False
    return _fake_ip_active


def _is_ip_literal(host):
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _check_ip(ip, host):
    ip = getattr(ip, "ipv4_mapped", None) or ip
    if ip.is_global:
        return
    if ip in _FAKE_IP and not _is_ip_literal(host) and fake_ip_active():
        return
    raise WebError("param_error", f"{host} 指向内网或本机地址（{ip}），不允许访问")


def check_public_url(url):
    """只允许访问公网的 http(s) 地址，防止模型被诱导去读本机或内网服务。

    这里是连接前的预检（给出清楚的错误信息）；真正的保证是连接建立后对对端 IP 的检查（_peer_check），
    否则 DNS 重绑定可以让预检和实际连接解析到不同的地址。
    """
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise WebError("param_error", f"只支持 http/https 链接，收到的是 {parts.scheme or '无协议'}")
    host = parts.hostname
    if not host:
        raise WebError("param_error", "链接里没有域名")
    try:
        infos = socket.getaddrinfo(host, parts.port or (443 if parts.scheme == "https" else 80),
                                   proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise WebError("exec_error", f"域名 {host} 无法解析，可能拼错了或网站已不存在") from None
    for info in infos:
        _check_ip(ipaddress.ip_address(info[4][0].split("%")[0]), host)


def _via_proxy(conn):
    """这一条连接是否经过 HTTP 代理：HTTPS 走 CONNECT 隧道时有 _tunnel_host；
    普通 HTTP 走代理时，连接目标就是代理主机。被 no_proxy 排除、直连的请求两者都不满足。"""
    if conn._tunnel_host:
        return True
    proxy_hosts = {urllib.parse.urlsplit(v).hostname for v in urllib.request.getproxies().values()
                   if isinstance(v, str) and "://" in v}
    return conn.host in proxy_hosts


def _peer_check(conn):
    # 只有这条连接确实经过代理时才跳过：此时对端是代理本身（常在本机），没法用对端地址判断，只靠预检。
    if _via_proxy(conn):
        return
    peer = conn.sock.getpeername()[0]
    _check_ip(ipaddress.ip_address(peer.split("%")[0]), conn.host)


class _CheckedHTTPConnection(http.client.HTTPConnection):
    def connect(self):
        super().connect()
        _peer_check(self)


class _CheckedHTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        super().connect()
        _peer_check(self)


class _CheckedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_CheckedHTTPConnection, req)


class _CheckedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_CheckedHTTPSConnection, req, context=self._context)


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    """跳转后的地址同样要检查，否则一个公网链接可以 302 到内网。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


# 打开模型给的链接用受检的 opener；搜索接口（必应、Tavily）地址是写死的，用普通 opener
_CHECKED_OPENER = urllib.request.build_opener(_CheckedHTTPHandler, _CheckedHTTPSHandler, _CheckedRedirect)
_PLAIN_OPENER = urllib.request.build_opener()


@dataclass
class Response:
    url: str            # 跳转后的最终地址
    content_type: str
    charset: str | None
    body: bytes
    truncated: bool     # 超过 max_bytes 被截断


def http_request(url, *, timeout, max_bytes=3_000_000, data=None, headers=None, check=True):
    if check:
        check_public_url(url)
    req = urllib.request.Request(url, data=data, headers=HEADERS | (headers or {}))
    opener = _CHECKED_OPENER if check else _PLAIN_OPENER
    try:
        with opener.open(req, timeout=timeout) as resp:
            body = resp.read(max_bytes + 1)
            return Response(resp.geturl(), resp.headers.get_content_type(), resp.headers.get_content_charset(),
                            body[:max_bytes], len(body) > max_bytes)
    except WebError:
        raise
    except urllib.error.HTTPError as e:
        hint = {403: "网站拒绝了访问（可能有反爬）", 404: "页面不存在", 429: "请求太频繁被限流"}.get(e.code, "")
        raise WebError("exec_error", f"HTTP {e.code}{('：' + hint) if hint else ''}") from None
    except (TimeoutError, socket.timeout):
        raise WebError("timeout", f"{timeout} 秒内没有响应") from None
    except urllib.error.URLError as e:
        if isinstance(e.reason, WebError):
            raise e.reason from None
        if isinstance(e.reason, (TimeoutError, socket.timeout)):
            raise WebError("timeout", f"{timeout} 秒内没有响应") from None
        raise WebError("exec_error", f"连接失败：{e.reason}") from None
    except (ConnectionError, OSError) as e:
        raise WebError("exec_error", f"连接失败：{type(e).__name__}: {e}") from None


def decode(resp):
    """按 Content-Type → <meta charset> → utf-8 → gb18030 的顺序解码；中文网站常见 gbk。"""
    candidates = [resp.charset]
    m = re.search(rb"""<meta[^>]+charset=["']?\s*([\w-]+)""", resp.body[:4096], re.I)
    if m:
        candidates.append(m.group(1).decode("ascii", "ignore"))
    for enc in candidates + ["utf-8", "gb18030"]:
        if not enc:
            continue
        if enc.lower() in ("gb2312", "gbk"):
            enc = "gb18030"   # 超集，少数生僻字用 gbk 解会报错
        try:
            return resp.body.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return resp.body.decode("utf-8", errors="replace")


# ---------------------------------------------------------------- 搜索


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


def _clean(fragment):
    text = re.sub(r"<[^>]+>", "", fragment)
    return re.sub(r"\s+", " ", strip_controls(html.unescape(text))).strip()


def _bing_target(href):
    """必应有时把链接包成 bing.com/ck/a?...&u=a1<base64>，还原成真实地址。"""
    href = html.unescape(href)
    if "bing.com/ck/a" in href:
        u = urllib.parse.parse_qs(urllib.parse.urlsplit(href).query).get("u", [""])[0]
        if u.startswith("a1"):
            raw = u[2:] + "=" * (-len(u[2:]) % 4)
            try:
                return base64.urlsafe_b64decode(raw).decode()
            except (ValueError, UnicodeDecodeError):
                pass
    return href


_ALGO = re.compile(r'<li class="b_algo"(.*?)</li>', re.S)
_TITLE = re.compile(r'<h2[^>]*>\s*<a[^>]*?href="([^"]+)"[^>]*>(.*?)</a>', re.S)
_SNIPPET = re.compile(r"<p[^>]*>(.*?)</p>", re.S)
_READ_MORE = re.compile(r'<a[^>]*class="b_algoReadMore".*?</a>', re.S)


def parse_bing(page):
    results, seen = [], set()
    for block in _ALGO.findall(page):
        t = _TITLE.search(block)
        if not t:
            continue
        url = _bing_target(t.group(1))
        if not url.startswith("http") or url in seen:
            continue
        after = block[t.end():]
        p = _SNIPPET.search(after)
        snippet = _clean(_READ_MORE.sub("", p.group(1) if p else after))
        seen.add(url)
        results.append(SearchResult(_clean(t.group(2)), url, snippet[:300]))
    return results


def search_bing(query, num, timeout):
    url = "https://cn.bing.com/search?" + urllib.parse.urlencode({"q": query, "count": max(num, 10)})
    page = decode(http_request(url, timeout=timeout, check=False))
    results = parse_bing(page)
    if not results and re.search(r"captcha|验证|challenge", page, re.I) and "b_results" not in page:
        raise WebError("exec_error", "必应要求人机验证，暂时拿不到结果")
    return results[:num]


def search_tavily(query, num, timeout):
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        raise WebError("exec_error", "没有设置 TAVILY_API_KEY")
    payload = json.dumps({"query": query, "max_results": num, "search_depth": "basic"}).encode()
    resp = http_request("https://api.tavily.com/search", timeout=timeout, data=payload, check=False,
                        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        items = json.loads(decode(resp)).get("results", [])
    except json.JSONDecodeError:
        raise WebError("exec_error", "Tavily 返回的不是 JSON") from None
    return [SearchResult(_clean(i.get("title", "")), i.get("url", ""), _clean(i.get("content", ""))[:300])
            for i in items if i.get("url")]


PROVIDERS = {"bing": ("必应", search_bing), "tavily": ("Tavily", search_tavily)}


def search(query, providers, num, timeout):
    """按顺序尝试搜索源，返回 (来源名, 结果列表)。没设 key 的 Tavily 直接跳过。

    某个源出错就换下一个；某个源正常返回但没有结果，也换下一个试试，全都没有才算「无结果」。
    """
    errors, empty_by = [], None
    for name in providers:
        if name == "tavily" and not os.getenv("TAVILY_API_KEY"):
            continue
        label, fn = PROVIDERS[name]
        try:
            results = fn(query, num, timeout)
        except WebError as e:
            errors.append((label, e))
            continue
        if results:
            return label, results
        empty_by = empty_by or label
    if empty_by:
        return empty_by, []
    kind = "timeout" if errors and all(e.kind == "timeout" for _, e in errors) else "exec_error"
    raise WebError(kind, "；".join(f"{label}：{e.reason}" for label, e in errors) or "没有可用的搜索源")


# ---------------------------------------------------------------- 网页正文

_SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "aside", "iframe", "template", "select", "button"}
_BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "main",
          "table", "ul", "ol", "blockquote", "pre", "dd", "dt", "hr", "figcaption", "header"}
_VOID = {"br", "hr", "img", "input", "meta", "link", "source", "wbr", "area", "base", "col", "embed", "param",
         "track"}
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_KEEP = "\x00"


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.title = [], ""
        self._skip_stack = []      # 只在对应的结束标签出现时出栈，容忍没闭合的标签
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP:
            self._skip_stack.append(tag)
        elif tag == "title":
            self._in_title = True
        elif tag in _HEADINGS:
            self.parts.append("\n" + _KEEP)   # 标题常常很短，打上标记，菜单过滤时不删
        elif tag in _BLOCK:
            self.parts.append("\n")
        elif tag == "td" or tag == "th":
            self.parts.append(" | ")

    def handle_startendtag(self, tag, attrs):
        if tag in _BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _VOID:
            return
        if self._skip_stack and tag in _SKIP:
            if tag in self._skip_stack:
                while self._skip_stack and self._skip_stack.pop() != tag:
                    pass
        elif tag == "title":
            self._in_title = False
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip_stack:
            self.parts.append(data)


def extract_text(page):
    """HTML → (标题, 正文)。去掉脚本、样式、导航、页脚，按块级元素分行，合并空白。"""
    parser = _TextExtractor()
    parser.feed(page)
    parser.close()
    lines = []
    for line in "".join(parser.parts).splitlines():
        line = re.sub(r"[ \t\u3000\xa0]+", " ", line).strip(" |")
        if line == _KEEP:
            continue
        if line and not (lines and lines[-1] == line):
            lines.append(line)
    return re.sub(r"\s+", " ", parser.title).strip(), "\n".join(_drop_menus(lines)).replace(_KEEP, "")


def _drop_menus(lines, short=8, run=5):
    """连续 ≥run 行、每行 ≤short 字的段落基本是没用 <nav> 包起来的菜单（「首页 / 新闻 / 体育…」），整段删掉。"""
    out, buf = [], []
    for line in lines + [None]:
        if line is not None and len(line) <= short and not line.startswith(_KEEP):
            buf.append(line)
            continue
        if len(buf) < run:
            out.extend(buf)
        buf = []
        if line is not None:
            out.append(line)
    return out


def fetch(url, timeout, max_bytes):
    """返回 dict(url, title, text, truncated, kind)。PDF、图片等二进制内容直接拒绝。"""
    resp = http_request(url, timeout=timeout, max_bytes=max_bytes)
    ctype = resp.content_type
    if ctype in ("text/html", "application/xhtml+xml"):
        title, text = extract_text(decode(resp))
    elif ctype.startswith("text/") or ctype in ("application/json", "application/xml"):
        title, text = "", decode(resp).strip()
    else:
        raise WebError("exec_error", f"这个链接是 {ctype} 文件，不是网页，工具读不了")
    return {"url": resp.url, "title": strip_controls(title), "text": strip_controls(text), "truncated": resp.truncated}


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("search", "fetch"):
        raise SystemExit('用法：python web.py search "关键词"  |  python web.py fetch URL')
    if sys.argv[1] == "search":
        source, found = search(sys.argv[2], ["bing", "tavily"], 6, 12)
        print(f"来源：{source}，{len(found)} 条")
        for i, r in enumerate(found, 1):
            print(f"[{i}] {r.title}\n    {r.url}\n    {r.snippet}")
    else:
        page = fetch(sys.argv[2], 15, 3_000_000)
        print(f"标题：{page['title']}\n地址：{page['url']}\n正文 {len(page['text'])} 字：\n")
        print(page["text"][:3000])
