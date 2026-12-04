"""Pipeline RAG leve sobre arquivos Markdown em /docs com batching e cache local."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from google import genai
from google.genai import types

from app.security import call_with_retry, extract_token_usage, sanitize_for_llm

RAG_SYSTEM_PROMPT = (
    "Você é um assistente de atendimento ao cliente. "
    "Responda apenas com base no contexto fornecido. "
    "Cite o nome do documento fonte na sua resposta."
)


@dataclass(frozen=True)
class DocumentChunk:
    """Representa uma seção de documento Markdown indexada para busca semântica."""

    source_document: str
    section_title: str
    content: str
    embedding: list[float]


@dataclass(frozen=True)
class RagAnswer:
    """Resultado consolidado de uma consulta RAG."""

    reply: str
    source_document: str
    score: float


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Calcula a similaridade de cosseno entre dois vetores numéricos."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def split_markdown_sections(filename: str, text: str) -> list[tuple[str, str]]:
    """Divide um arquivo Markdown por cabeçalhos `##`, preservando o contexto do título."""
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    current_title = filename
    current_lines: list[str] = []

    for line in lines:
        if line.startswith("## "):
            body = "\n".join(current_lines).strip()
            has_content = any(
                item.strip() and not item.startswith("# ")
                for item in current_lines
            )
            if body and has_content:
                sections.append((current_title, body))
            current_title = line.lstrip("#").strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    trailing_body = "\n".join(current_lines).strip()
    if trailing_body:
        sections.append((current_title, trailing_body))

    return sections


class KnowledgeBaseRAG:
    """Indexador em lote e buscador semântico para a base de conhecimento em Markdown."""

    def __init__(
        self,
        client: genai.Client | None,
        docs_dir: str = "docs",
        cache_path: str = "docs_embeddings.json",
        generation_model: str = "gemini-2.5-flash",
        embedding_model: str = "text-embedding-004",
        similarity_threshold: float = 0.55,
        max_retries: int = 2,
    ) -> None:
        self.client = client
        self.docs_dir = Path(docs_dir)
        self.cache_path = Path(cache_path)
        self.generation_model = generation_model
        self.embedding_model = embedding_model
        self.similarity_threshold = similarity_threshold
        self.max_retries = max_retries
        self.chunks: list[DocumentChunk] = []
        self.last_usage: tuple[int, int, int] = (0, 0, 0)

    def _compute_docs_hash(self, md_files: list[Path]) -> str:
        """Gera hash SHA-256 determinístico do conteúdo atual de `/docs/*.md`."""
        hasher = hashlib.sha256()
        for path in sorted(md_files):
            hasher.update(path.name.encode("utf-8"))
            hasher.update(path.read_bytes())
        return hasher.hexdigest()

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Solicita vetores de embedding em lote (uma única requisição HTTP) via API Gemini."""
        if not texts:
            return []
        if self.client is None:
            raise RuntimeError("Cliente Gemini não configurado para gerar embeddings.")
        client = self.client
        payload: str | list[str] = texts[0] if len(texts) == 1 else texts
        result = call_with_retry(
            lambda: client.models.embed_content(
                model=self.embedding_model,
                contents=payload,
            ),
            max_retries=self.max_retries,
        )
        return [list(item.values) for item in result.embeddings]

    def _embed_text(self, text: str) -> list[float]:
        """Solicita o vetor de embedding para um único texto."""
        return self._embed_texts([text])[0]

    def _load_from_cache(self, expected_hash: str) -> bool:
        """Carrega chunks e embeddings do disco se o hash dos arquivos coincidir."""
        if not self.cache_path.exists():
            return False
        try:
            payload: dict[str, Any] = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False

        if payload.get("docs_hash") != expected_hash:
            return False

        self.chunks = [
            DocumentChunk(
                source_document=item["source_document"],
                section_title=item["section_title"],
                content=item["content"],
                embedding=item["embedding"],
            )
            for item in payload.get("chunks", [])
        ]
        return len(self.chunks) > 0

    def _save_to_cache(self, docs_hash: str) -> None:
        """Persiste os embeddings calculados em JSON local para reuso entre inicializações."""
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "docs_hash": docs_hash,
            "chunks": [
                {
                    "source_document": chunk.source_document,
                    "section_title": chunk.section_title,
                    "content": chunk.content,
                    "embedding": chunk.embedding,
                }
                for chunk in self.chunks
            ],
        }
        self.cache_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load_or_build_index(self) -> int:
        """Carrega o índice do cache ou indexa todos os trechos de `/docs/*.md` em lote."""
        if not self.docs_dir.exists():
            self.chunks = []
            return 0

        md_files = sorted(self.docs_dir.glob("*.md"))
        if not md_files:
            self.chunks = []
            return 0

        docs_hash = self._compute_docs_hash(md_files)
        if self._load_from_cache(docs_hash):
            return len(self.chunks)

        if self.client is None:
            self.chunks = []
            return 0

        raw_sections: list[tuple[str, str, str]] = []
        texts_to_embed: list[str] = []
        for path in md_files:
            content = path.read_text(encoding="utf-8")
            for section_title, section_body in split_markdown_sections(path.name, content):
                raw_sections.append((path.name, section_title, section_body))
                texts_to_embed.append(f"{path.name} - {section_title}\n{section_body}")

        vectors = self._embed_texts(texts_to_embed)
        self.chunks = [
            DocumentChunk(
                source_document=doc_name,
                section_title=section_title,
                content=section_body,
                embedding=vector,
            )
            for (doc_name, section_title, section_body), vector in zip(
                raw_sections, vectors, strict=True
            )
        ]
        self._save_to_cache(docs_hash)
        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 2) -> list[tuple[DocumentChunk, float]]:
        """Retorna os `top_k` trechos mais similares à consulta ordenados por score."""
        if not self.chunks:
            return []

        query_vector = self._embed_text(query)
        scored = [
            (chunk, _cosine_similarity(query_vector, chunk.embedding))
            for chunk in self.chunks
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def answer_question(self, query: str) -> RagAnswer | None:
        """Busca contexto relevante e gera resposta ancorada; retorna `None` abaixo do limiar."""
        self.last_usage = (0, 0, 0)
        matches = self.retrieve(query, top_k=2)
        if not matches:
            return None

        best_chunk, best_score = matches[0]
        if best_score < self.similarity_threshold:
            return None

        relevant = [
            (chunk, score)
            for chunk, score in matches
            if score >= self.similarity_threshold
        ]
        context_blocks = "\n\n".join(
            f"[Documento: {chunk.source_document} | Seção: {chunk.section_title}]\n{chunk.content}"
            for chunk, _ in relevant
        )

        if self.client is None:
            raise RuntimeError("Cliente Gemini não configurado para gerar resposta RAG.")
        client = self.client

        safe_query = sanitize_for_llm(query)
        prompt = (
            f"Contexto recuperado da base de conhecimento:\n{context_blocks}\n\n"
            f"Pergunta do cliente:\n{safe_query}\n\n"
            f"Responda de forma clara e objetiva citando explicitamente o documento fonte "
            f"({best_chunk.source_document})."
        )
        response = call_with_retry(
            lambda: client.models.generate_content(
                model=self.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=RAG_SYSTEM_PROMPT,
                    temperature=0.1,
                ),
            ),
            max_retries=self.max_retries,
        )
        self.last_usage = extract_token_usage(response)

        reply_text = (response.text or "").strip()
        if best_chunk.source_document not in reply_text:
            reply_text = f"{reply_text}\n\nFonte: {best_chunk.source_document}".strip()

        return RagAnswer(
            reply=reply_text,
            source_document=best_chunk.source_document,
            score=best_score,
        )
