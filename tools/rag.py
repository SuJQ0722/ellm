"""
RAG Tool — Local Knowledge Base with Vector Retrieval

Uses sentence-transformers for embedding + FAISS for vector search.
Falls back to keyword matching (BM25-like) when dependencies unavailable.

Knowledge base sources:
  - data/*.json (system topology, parameters)
  - assets/*.pdf (technical documentation)
  - data/knowledge/ (user-added documents: .txt, .md, .pdf, .csv)
"""

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from dotenv import load_dotenv
    load_dotenv(Path(_PROJECT_ROOT) / ".env")
except ImportError:
    pass

KNOWLEDGE_DIR = Path(_PROJECT_ROOT) / "data" / "knowledge"
DATA_DIR = Path(_PROJECT_ROOT) / "data"
ASSETS_DIR = Path(_PROJECT_ROOT) / "assets"
INDEX_CACHE_PATH = Path(_PROJECT_ROOT) / "data" / "output" / ".rag_index.npz"


@dataclass
class RAGChunk:
    text: str
    source: str
    chunk_id: int = 0


@dataclass
class RAGResult:
    ok: bool
    query: str
    chunks: List[RAGChunk] = field(default_factory=list)
    answer: str = ""
    error: str = ""


def _chunk_text(text: str, source: str, chunk_size: int = 500, overlap: int = 100) -> List[RAGChunk]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(RAGChunk(text=chunk_text, source=source, chunk_id=idx))
            idx += 1
        start += chunk_size - overlap
    return chunks


def _load_json_docs() -> List[RAGChunk]:
    """Load JSON files from data/ as chunks."""
    chunks = []
    for json_file in DATA_DIR.glob("*.json"):
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
            text = json.dumps(data, ensure_ascii=False, indent=2)
            chunks.extend(_chunk_text(text, source=json_file.name))
        except Exception:
            continue
    return chunks


def _load_text_docs() -> List[RAGChunk]:
    """Load txt/md/csv from knowledge directory."""
    chunks = []
    if not KNOWLEDGE_DIR.exists():
        KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
        return chunks

    for f in KNOWLEDGE_DIR.iterdir():
        if f.suffix.lower() in (".txt", ".md", ".csv"):
            try:
                text = f.read_text(encoding="utf-8", errors="ignore")
                chunks.extend(_chunk_text(text, source=f.name))
            except Exception:
                continue
    return chunks


def _load_pdf_docs() -> List[RAGChunk]:
    """Load PDF files as text chunks (requires PyMuPDF)."""
    chunks = []
    pdf_files = list(ASSETS_DIR.glob("*.pdf")) + list(KNOWLEDGE_DIR.glob("*.pdf")) if KNOWLEDGE_DIR.exists() else list(ASSETS_DIR.glob("*.pdf"))

    try:
        import fitz
    except ImportError:
        return chunks

    for pdf_path in pdf_files:
        try:
            doc = fitz.open(str(pdf_path))
            full_text = ""
            for page in doc:
                full_text += page.get_text() + "\n"
            doc.close()
            if full_text.strip():
                chunks.extend(_chunk_text(full_text, source=pdf_path.name))
        except Exception:
            continue
    return chunks


class KnowledgeBase:
    """Vector-based knowledge base with FAISS indexing."""

    def __init__(self):
        self._chunks: List[RAGChunk] = []
        self._embeddings: Optional[np.ndarray] = None
        self._model = None
        self._use_vector: bool = False
        self._loaded: bool = False

    def _try_load_model(self):
        """Try loading sentence-transformers model."""
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
            self._use_vector = True
        except ImportError:
            self._use_vector = False

    def load(self, force_rebuild: bool = False):
        """Load all documents and build index."""
        if self._loaded and not force_rebuild:
            return

        self._chunks = []
        self._chunks.extend(_load_json_docs())
        self._chunks.extend(_load_text_docs())
        self._chunks.extend(_load_pdf_docs())

        if not self._chunks:
            self._loaded = True
            return

        self._try_load_model()

        if self._use_vector and self._model is not None:
            texts = [c.text for c in self._chunks]
            self._embeddings = self._model.encode(texts, show_progress_bar=False)
        else:
            self._embeddings = None

        self._loaded = True

    def query(self, question: str, top_k: int = 5) -> List[RAGChunk]:
        """Retrieve most relevant chunks for a question."""
        if not self._loaded:
            self.load()

        if not self._chunks:
            return []

        if self._use_vector and self._model is not None and self._embeddings is not None:
            return self._vector_search(question, top_k)
        else:
            return self._keyword_search(question, top_k)

    def _vector_search(self, question: str, top_k: int) -> List[RAGChunk]:
        """FAISS / numpy cosine similarity search."""
        q_emb = self._model.encode([question], show_progress_bar=False)

        similarities = np.dot(self._embeddings, q_emb.T).flatten()
        norm_a = np.linalg.norm(self._embeddings, axis=1)
        norm_b = np.linalg.norm(q_emb)
        if norm_b > 0:
            similarities = similarities / (norm_a * norm_b + 1e-8)

        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [self._chunks[i] for i in top_indices if similarities[i] > 0.1]

    def _keyword_search(self, question: str, top_k: int) -> List[RAGChunk]:
        """BM25-like keyword matching fallback."""
        keywords = set(re.findall(r"[\w一-鿿]+", question.lower()))
        if not keywords:
            return self._chunks[:top_k]

        scored: List[Tuple[float, int]] = []
        for i, chunk in enumerate(self._chunks):
            chunk_lower = chunk.text.lower()
            score = sum(1.0 for kw in keywords if kw in chunk_lower)
            if score > 0:
                scored.append((score, i))

        scored.sort(key=lambda x: -x[0])
        return [self._chunks[i] for _, i in scored[:top_k]]

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def sources(self) -> List[str]:
        return list(set(c.source for c in self._chunks))


_kb_instance: Optional[KnowledgeBase] = None


def get_knowledge_base() -> KnowledgeBase:
    """Get singleton knowledge base instance."""
    global _kb_instance
    if _kb_instance is None:
        _kb_instance = KnowledgeBase()
        _kb_instance.load()
    return _kb_instance


def rag_query(question: str, top_k: int = 5, generate_answer: bool = False) -> RAGResult:
    """
    Query the local knowledge base.

    Args:
        question: Natural language question
        top_k: Number of chunks to retrieve
        generate_answer: If True, use LLM to generate answer from retrieved context
    """
    kb = get_knowledge_base()
    chunks = kb.query(question, top_k=top_k)

    if not chunks:
        return RAGResult(ok=True, query=question, chunks=[], answer="知识库中未找到相关内容。")

    answer = ""
    if generate_answer:
        try:
            from llm.llm_client import LLMClient
            llm = LLMClient()
            if llm.available:
                context = "\n\n".join(
                    f"[{c.source}] {c.text}" for c in chunks
                )
                prompt = (
                    f"基于以下知识库内容回答问题。如果内容不足以回答，请说明。\n\n"
                    f"知识库内容：\n{context}\n\n"
                    f"问题：{question}\n\n"
                    f"请用中文简洁回答："
                )
                answer = llm.chat([{"role": "user", "content": prompt}])
        except Exception as e:
            answer = f"LLM 生成回答失败: {e}"

    if not answer:
        answer = "\n\n".join(f"[{c.source}] {c.text[:200]}" for c in chunks[:3])

    return RAGResult(ok=True, query=question, chunks=chunks, answer=answer)


def add_document(file_path: str) -> Dict:
    """Add a document to the knowledge base directory."""
    src = Path(file_path)
    if not src.exists():
        return {"ok": False, "error": f"File not found: {file_path}"}

    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    dst = KNOWLEDGE_DIR / src.name

    import shutil
    shutil.copy2(str(src), str(dst))

    global _kb_instance
    _kb_instance = None

    return {"ok": True, "path": str(dst), "message": f"Added {src.name} to knowledge base"}


if __name__ == "__main__":
    kb = get_knowledge_base()
    print(f"Knowledge base: {kb.chunk_count} chunks from {kb.sources}")
    print(f"Vector search: {kb._use_vector}")

    q = sys.argv[1] if len(sys.argv) > 1 else "微电网拓扑结构"
    result = rag_query(q, top_k=3)
    print(f"\nQuery: {result.query}")
    print(f"Found: {len(result.chunks)} chunks")
    for c in result.chunks:
        print(f"  [{c.source}] {c.text[:100]}...")
