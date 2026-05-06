"""
Universal Multimodal LLM Client

Reads configuration from .env (python-dotenv) with fallback to env vars:
  LLM_BASE_URL   — API endpoint (OpenAI-compatible)
  LLM_MODEL_NAME — model identifier
  LLM_API_KEY    — bearer token

Supports: text chat, vision (base64 images), PDF reading, CSV reading, local image reading.
Features: TTL-based response cache, concurrency limiter.
"""

import base64
import hashlib
import io
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

try:
    from dotenv import load_dotenv
    load_dotenv(_PROJECT_ROOT / ".env")
except ImportError:
    pass


class _ResponseCache:
    """Simple TTL cache for LLM responses."""

    def __init__(self, ttl_seconds: float = 300.0, max_entries: int = 64):
        self._ttl = ttl_seconds
        self._max = max_entries
        self._store: Dict[str, Tuple[float, str]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[str]:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            ts, value = entry
            if time.time() - ts > self._ttl:
                del self._store[key]
                return None
            return value

    def put(self, key: str, value: str) -> None:
        with self._lock:
            if len(self._store) >= self._max:
                oldest_key = min(self._store, key=lambda k: self._store[k][0])
                del self._store[oldest_key]
            self._store[key] = (time.time(), value)


class _ConcurrencyLimiter:
    """Semaphore-based concurrency limiter for API calls."""

    def __init__(self, max_concurrent: int = 2):
        self._sem = threading.Semaphore(max_concurrent)

    def acquire(self, timeout: float = 120.0) -> bool:
        return self._sem.acquire(timeout=timeout)

    def release(self) -> None:
        self._sem.release()


_global_cache = _ResponseCache(ttl_seconds=300.0, max_entries=64)
_global_limiter = _ConcurrencyLimiter(max_concurrent=2)


class LLMClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: float = 120.0,
        use_cache: bool = True,
    ):
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "")).rstrip("/")
        self.model_name = model_name or os.getenv("LLM_MODEL_NAME", "")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.timeout_s = timeout_s
        self.use_cache = use_cache

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.base_url and self.model_name)

    def _make_cache_key(self, messages: List[Dict], temperature: float) -> str:
        raw = f"{self.model_name}:{temperature}:{str(messages)}"
        return hashlib.md5(raw.encode()).hexdigest()

    def _request(self, messages: List[Dict], temperature: float = 0.3,
                 max_tokens: int = 4096) -> str:
        if not self.available:
            raise RuntimeError(
                "LLM client not configured. Set LLM_BASE_URL, LLM_MODEL_NAME, "
                "LLM_API_KEY in .env or environment."
            )

        if self.use_cache:
            cache_key = self._make_cache_key(messages, temperature)
            cached = _global_cache.get(cache_key)
            if cached is not None:
                return cached

        if not _global_limiter.acquire(timeout=self.timeout_s):
            raise RuntimeError("LLM concurrency limit reached, request timed out")

        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                resp.raise_for_status()
                data = resp.json()
            result = data["choices"][0]["message"]["content"]

            if self.use_cache:
                _global_cache.put(cache_key, result)

            return result
        finally:
            _global_limiter.release()

    def chat(self, messages: List[Dict], temperature: float = 0.3,
             max_tokens: int = 4096) -> str:
        return self._request(messages, temperature, max_tokens)

    def vision(self, prompt: str, image_base64: str,
               temperature: float = 0.3, max_tokens: int = 4096) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}",
                        },
                    },
                ],
            }
        ]
        return self._request(messages, temperature, max_tokens)

    def read_image(self, prompt: str, image_path: str,
                   temperature: float = 0.3) -> str:
        p = Path(image_path)
        if not p.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        suffix = p.suffix.lower().lstrip(".")
        mime_map = {"png": "png", "jpg": "jpeg", "jpeg": "jpeg",
                    "gif": "gif", "webp": "webp", "bmp": "bmp"}
        mime = mime_map.get(suffix, "png")
        img_b64 = base64.b64encode(p.read_bytes()).decode("utf-8")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{mime};base64,{img_b64}",
                        },
                    },
                ],
            }
        ]
        return self._request(messages, temperature)

    def read_pdf(self, prompt: str, pdf_path: str,
                 max_pages: int = 5, temperature: float = 0.3) -> str:
        p = Path(pdf_path)
        if not p.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        try:
            import fitz  # PyMuPDF
        except ImportError:
            pdf_b64 = base64.b64encode(p.read_bytes()).decode("utf-8")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:application/pdf;base64,{pdf_b64}",
                            },
                        },
                    ],
                }
            ]
            return self._request(messages, temperature)

        doc = fitz.open(str(p))
        pages_to_read = min(len(doc), max_pages)
        content_parts: List[Dict] = [{"type": "text", "text": prompt}]
        for i in range(pages_to_read):
            page = doc[i]
            pix = page.get_pixmap(dpi=150)
            img_bytes = pix.tobytes("png")
            img_b64 = base64.b64encode(img_bytes).decode("utf-8")
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
            })
        doc.close()
        messages = [{"role": "user", "content": content_parts}]
        return self._request(messages, temperature)

    def read_csv(self, prompt: str, csv_path: str,
                 max_rows: int = 100, temperature: float = 0.3) -> str:
        p = Path(csv_path)
        if not p.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        import pandas as pd
        df = pd.read_csv(p, encoding="utf-8-sig", nrows=max_rows)
        csv_text = df.to_string(index=False, max_rows=max_rows)
        full_prompt = f"{prompt}\n\n数据内容（前{max_rows}行）:\n```\n{csv_text}\n```"
        messages = [{"role": "user", "content": full_prompt}]
        return self._request(messages, temperature)

if __name__ == "__main__":
    client = LLMClient()
    if not client.available:
        print("LLM client not configured. Please set LLM_BASE_URL, LLM_MODEL_NAME, "
              "LLM_API_KEY in .env or environment.")
    else:
        response = client.chat([{"role": "user", "content": "Hello, LLM!"}])
        print("LLM Response:", response)