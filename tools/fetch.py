"""
Web Fetch Tool — fetch a URL and extract readable content.

Default: Jina Reader API (r.jina.ai) for clean markdown extraction.
Fallback: raw httpx + HTML parsing when Jina is unavailable.
"""

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from dotenv import load_dotenv
    load_dotenv(Path(_PROJECT_ROOT) / ".env")
except ImportError:
    pass


@dataclass
class FetchResult:
    ok: bool
    url: str
    title: str = ""
    content: str = ""
    content_length: int = 0
    error: str = ""


def _extract_text_from_html(html: str) -> tuple:
    """Extract title and main text from HTML, stripping scripts/styles."""
    title = ""
    title_match = re.search(r"<title[^>]*>(.*?)</title>", html, re.DOTALL | re.IGNORECASE)
    if title_match:
        title = re.sub(r"<[^>]+>", "", title_match.group(1)).strip()

    for tag in ("script", "style", "nav", "header", "footer", "aside"):
        html = re.sub(rf"<{tag}[^>]*>.*?</{tag}>", "", html, flags=re.DOTALL | re.IGNORECASE)

    html = re.sub(r"<!--.*?-->", "", html, flags=re.DOTALL)

    text = re.sub(r"<br\s*/?>", "\n", html, flags=re.IGNORECASE)
    text = re.sub(r"</(p|div|h[1-6]|li|tr)>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)

    from html import unescape
    text = unescape(text)

    lines = [line.strip() for line in text.splitlines()]
    lines = [l for l in lines if l]
    content = "\n".join(lines)

    content = re.sub(r"\n{3,}", "\n\n", content)
    content = re.sub(r" {2,}", " ", content)

    return title, content


def _fetch_via_jina(url: str, max_chars: int = 8000, timeout_s: float = 15.0) -> FetchResult:
    """Fetch via Jina Reader API — returns clean markdown."""
    import httpx

    api_key = os.getenv("JINA_API_KEY", "")
    jina_url = f"https://r.jina.ai/{url}"
    headers = {"Accept": "text/markdown"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        resp = httpx.get(jina_url, headers=headers, timeout=timeout_s, follow_redirects=True)
        resp.raise_for_status()
    except Exception as e:
        return FetchResult(ok=False, url=url, error=f"Jina fetch failed: {e}")

    content = resp.text
    title_match = re.match(r"^#\s+(.+)", content)
    title = title_match.group(1).strip() if title_match else url.split("/")[-1]

    if len(content) > max_chars:
        content = content[:max_chars] + f"\n\n[Truncated: original {len(resp.text)} chars]"

    return FetchResult(ok=True, url=url, title=title, content=content, content_length=len(content))


def _fetch_via_httpx(url: str, max_chars: int = 8000, timeout_s: float = 15.0) -> FetchResult:
    """Fetch via raw httpx + HTML parsing (fallback)."""
    import httpx

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    try:
        resp = httpx.get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; EnergyBot/1.0)",
                "Accept": "text/html,application/xhtml+xml,text/plain,*/*",
            },
            timeout=timeout_s,
            follow_redirects=True,
        )
        resp.raise_for_status()
    except Exception as e:
        return FetchResult(ok=False, url=url, error=str(e))

    content_type = resp.headers.get("content-type", "")

    if "text/html" in content_type or "xhtml" in content_type:
        title, content = _extract_text_from_html(resp.text)
    elif "text/" in content_type or "json" in content_type or "xml" in content_type:
        title = url.split("/")[-1] or url
        content = resp.text
    else:
        return FetchResult(ok=False, url=url, error=f"Unsupported content-type: {content_type}")

    if len(content) > max_chars:
        content = content[:max_chars] + f"\n\n[Truncated: original {len(resp.text)} chars]"

    return FetchResult(ok=True, url=url, title=title, content=content, content_length=len(content))


def fetch_url(url: str, max_chars: int = 8000, timeout_s: float = 15.0, engine: str = "jina") -> FetchResult:
    """
    Fetch a URL and return extracted text content.

    Default engine: jina (Jina Reader API, returns clean markdown).
    Fallback: httpx (raw HTML parsing).
    """
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    if engine == "jina":
        result = _fetch_via_jina(url, max_chars, timeout_s)
        if not result.ok:
            return _fetch_via_httpx(url, max_chars, timeout_s)
        return result
    else:
        return _fetch_via_httpx(url, max_chars, timeout_s)


if __name__ == "__main__":
    test_url = sys.argv[1] if len(sys.argv) > 1 else "https://example.com"
    result = fetch_url(test_url)
    print(f"OK: {result.ok}, Title: {result.title}")
    print(f"Content ({result.content_length} chars):")
    print(result.content[:500])
