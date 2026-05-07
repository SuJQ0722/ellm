"""
Web Search Tool — DuckDuckGo (free) + Serper (Google, API key required)

Provides a unified `search(query, engine, max_results)` interface.
"""

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from dotenv import load_dotenv
    load_dotenv(Path(_PROJECT_ROOT) / ".env")
except ImportError:
    pass


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


@dataclass
class SearchResponse:
    ok: bool
    query: str
    engine: str
    results: List[SearchResult] = field(default_factory=list)
    error: str = ""


def search_duckduckgo(query: str, max_results: int = 5) -> SearchResponse:
    """Search via DuckDuckGo HTML (no API key needed)."""
    import httpx

    try:
        resp = httpx.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers={"User-Agent": "Mozilla/5.0 (compatible; EnergyBot/1.0)"},
            timeout=15.0,
            follow_redirects=True,
        )
        resp.raise_for_status()
    except Exception as e:
        return SearchResponse(ok=False, query=query, engine="duckduckgo", error=str(e))

    results: List[SearchResult] = []
    html = resp.text

    import re
    blocks = re.findall(
        r'<a[^>]+class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>.*?'
        r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
        html, re.DOTALL,
    )
    for url, title, snippet in blocks[:max_results]:
        title_clean = re.sub(r"<[^>]+>", "", title).strip()
        snippet_clean = re.sub(r"<[^>]+>", "", snippet).strip()
        if url.startswith("//duckduckgo.com/l/?uddg="):
            from urllib.parse import unquote
            url = unquote(url.split("uddg=")[1].split("&")[0])
        results.append(SearchResult(title=title_clean, url=url, snippet=snippet_clean))

    return SearchResponse(ok=True, query=query, engine="duckduckgo", results=results)


def search_serper(query: str, max_results: int = 5) -> SearchResponse:
    """Search via Serper.dev Google Search API (requires SERPER_API_KEY in .env)."""
    import httpx

    api_key = os.getenv("SERPER_API_KEY", "")
    if not api_key:
        return SearchResponse(ok=False, query=query, engine="serper", error="SERPER_API_KEY not set")

    try:
        resp = httpx.post(
            "https://google.serper.dev/search",
            json={"q": query, "num": max_results},
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            timeout=15.0,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        return SearchResponse(ok=False, query=query, engine="serper", error=str(e))

    results: List[SearchResult] = []
    for item in data.get("organic", [])[:max_results]:
        results.append(SearchResult(
            title=item.get("title", ""),
            url=item.get("link", ""),
            snippet=item.get("snippet", ""),
        ))

    return SearchResponse(ok=True, query=query, engine="serper", results=results)


def search(query: str, engine: str = "serper", max_results: int = 5) -> SearchResponse:
    """
    Unified search interface.

    Default engine: serper (Google Search via Serper.dev).
    Fallback: duckduckgo (free, no API key).
    """
    if engine == "serper":
        result = search_serper(query, max_results)
        if not result.ok and "not set" in result.error:
            return search_duckduckgo(query, max_results)
        return result
    elif engine == "duckduckgo":
        return search_duckduckgo(query, max_results)
    else:
        return search_serper(query, max_results)


if __name__ == "__main__":
    import json
    q = sys.argv[1] if len(sys.argv) > 1 else "电力市场 政策 2024"
    result = search(q)
    print(f"Engine: {result.engine}, OK: {result.ok}")
    for r in result.results:
        print(f"  [{r.title}] {r.url}\n    {r.snippet[:80]}")
