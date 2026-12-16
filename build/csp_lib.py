"""Content-Security-Policy for the static site: per-page hashes, no unsafe-inline.

GitHub Pages cannot set response headers, so every HTML page carries a
<meta http-equiv="Content-Security-Policy"> tag. Inline <script> and <style>
blocks are allowed by SHA-256 hash of their text, and static style="" attributes
by exact-value hash (style-src-attr 'unsafe-hashes'). Inline event handler
attributes (onclick=...) are rejected: move the handler into a script.

    build/make_csp.py           stamp / refresh every page's <meta> CSP
    build/make_csp.py --check   CI: fail if any page is stale
    build/make_csp.py FILE...   stamp specific files (no --check)

make_coverage_page.py calls apply_csp() on its generated page so the page
generator and this checker can never disagree.
"""
import base64
import hashlib
import html.parser
import re

# Directives shared by every page. script-src / style-src / style-src-attr are
# built per page from its inline content.
OTHER_DIRECTIVES = (
    "default-src 'self'",
    "img-src 'self' data: https:",
    "font-src 'self' data:",
    "connect-src 'self' https://ecocompute-estimator.zhanghongping1982.workers.dev",
    "base-uri 'self'",
    "form-action 'self'",
    "object-src 'none'",
    "frame-src 'none'",
)

META_TAG_RE = re.compile(
    r'<meta\b[^>]*http-equiv\s*=\s*["\']Content-Security-Policy["\'][^>]*>',
    re.I)
META_CONTENT_RE = re.compile(r'(\bcontent\s*=\s*)(["\'])(.*?)\2', re.I | re.S)
CHARSET_META_RE = re.compile(r'<meta\s+charset\s*=\s*["\'][^"\']+["\']\s*/?>', re.I)
HANDLER_ATTR_RE = re.compile(r"^on[a-z]+$")


def _hash_token(text):
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return "'sha256-%s'" % base64.b64encode(digest).decode("ascii")


def _lf(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


class _PageScanner(html.parser.HTMLParser):
    """Collect inline script/style text, style attributes and event handlers."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.scripts = []
        self.styles = []
        self.style_attrs = []
        self.handlers = []
        self._raw_tag = None
        self._raw_buf = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for name, _value in attrs.items():
            if HANDLER_ATTR_RE.match(name):
                self.handlers.append((tag, name))
        if tag == "style":
            self._raw_tag = tag
            self._raw_buf = []
        elif tag == "script":
            if "src" not in attrs:
                self._raw_tag = tag
                self._raw_buf = []
        elif "style" in attrs and attrs["style"] is not None:
            self.style_attrs.append(attrs["style"])

    def handle_data(self, data):
        if self._raw_tag:
            self._raw_buf.append(data)

    def handle_endtag(self, tag):
        if self._raw_tag == tag:
            text = "".join(self._raw_buf)
            if tag == "script":
                self.scripts.append(text)
            else:
                self.styles.append(text)
            self._raw_tag = None
            self._raw_buf = []


def analyze(html_text):
    """Return (policy, problems) for one page's HTML text."""
    scanner = _PageScanner()
    scanner.feed(_lf(html_text))
    scanner.close()

    problems = ["inline event handler %s= on <%s>" % (name, tag)
                for tag, name in scanner.handlers]

    script_hashes = sorted({_hash_token(_lf(t)) for t in scanner.scripts if t.strip()})
    style_hashes = sorted({_hash_token(_lf(t)) for t in scanner.styles if t.strip()})
    attr_hashes = sorted({_hash_token(_lf(v))
                          for v in scanner.style_attrs if v.strip()})

    parts = [
        OTHER_DIRECTIVES[0],
        " ".join(["script-src", "'self'"] + script_hashes),
        " ".join(["style-src", "'self'"] + style_hashes),
    ]
    if attr_hashes:
        parts.append(" ".join(["style-src-attr", "'unsafe-hashes'"] + attr_hashes))
    else:
        parts.append("style-src-attr 'none'")
    parts.extend(OTHER_DIRECTIVES[1:])
    return "; ".join(parts), problems


def apply_csp(html_text):
    """Return html_text with its <meta> CSP set to the page's hash policy."""
    policy, problems = analyze(html_text)
    if problems:
        raise ValueError("cannot emit CSP: " + "; ".join(problems))

    m = META_TAG_RE.search(html_text)
    if m:
        tag = m.group(0)
        new_tag, count = META_CONTENT_RE.subn(
            lambda mm: mm.group(1) + '"' + policy + '"', tag, count=1)
        if count != 1:
            raise ValueError("CSP meta tag has no content attribute: " + tag[:120])
        return html_text[:m.start()] + new_tag + html_text[m.end():]

    m = CHARSET_META_RE.search(html_text)
    if not m:
        raise ValueError("no <meta charset> and no CSP meta tag to anchor an insertion")
    eol = "\r\n" if "\r\n" in html_text else "\n"
    line_start = html_text.rfind("\n", 0, m.start()) + 1
    indent = html_text[line_start:m.start()]
    if indent.strip():
        indent = ""
    tag = '<meta http-equiv="Content-Security-Policy" content="%s" />' % policy
    return html_text[:m.end()] + eol + indent + tag + html_text[m.end():]
