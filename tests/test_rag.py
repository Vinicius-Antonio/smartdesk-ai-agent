"""Testes unitários do pipeline RAG, chunking, cache em disco e limiar de similaridade."""

from pathlib import Path
from types import SimpleNamespace

from app.agent.rag import KnowledgeBaseRAG, split_markdown_sections
from tests.conftest import FakeGenAIClient


def test_split_markdown_sections_splits_by_h2() -> None:
    sample = (
        "# Título Principal\n\n"
        "## Seção Um\nConteúdo da seção um.\n\n"
        "## Seção Dois\nConteúdo da seção dois."
    )
    sections = split_markdown_sections("exemplo.md", sample)

    assert len(sections) == 2
    assert sections[0][0] == "Seção Um"
    assert "Conteúdo da seção um." in sections[0][1]
    assert sections[1][0] == "Seção Dois"
    assert "Conteúdo da seção dois." in sections[1][1]


def test_rag_builds_and_reuses_disk_cache(
    tmp_path: Path,
    fake_genai_client: FakeGenAIClient,
) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "politica.md").write_text(
        "# Política\n\n## Trocas\nPrazo de 7 dias corridos.",
        encoding="utf-8",
    )
    cache_path = tmp_path / "docs_embeddings.json"
    fake_genai_client.models.embed_vectors = {"Trocas": [1.0, 0.0, 0.0]}

    rag_first = KnowledgeBaseRAG(
        client=fake_genai_client,  # type: ignore[arg-type]
        docs_dir=str(docs_dir),
        cache_path=str(cache_path),
    )
    count_first = rag_first.load_or_build_index()

    assert count_first == 1
    assert cache_path.exists()
    assert len(fake_genai_client.models.embed_calls) == 1

    # Segunda instância deve carregar diretamente do cache JSON sem chamar API
    rag_second = KnowledgeBaseRAG(
        client=fake_genai_client,  # type: ignore[arg-type]
        docs_dir=str(docs_dir),
        cache_path=str(cache_path),
    )
    count_second = rag_second.load_or_build_index()

    assert count_second == 1
    assert len(fake_genai_client.models.embed_calls) == 1


def test_rag_answers_when_similarity_above_threshold(
    tmp_path: Path,
    fake_genai_client: FakeGenAIClient,
) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "politica_trocas.md").write_text(
        "# Trocas\n\n## Arrependimento\nVocê tem 7 dias para devolver.",
        encoding="utf-8",
    )
    fake_genai_client.models.embed_vectors = {
        "Arrependimento": [1.0, 0.0, 0.0],
        "devolver": [0.95, 0.05, 0.0],
    }
    fake_genai_client.models.generate_responses.append(
        SimpleNamespace(text="Você tem até 7 dias corridos. Fonte: politica_trocas.md")
    )

    rag = KnowledgeBaseRAG(
        client=fake_genai_client,  # type: ignore[arg-type]
        docs_dir=str(docs_dir),
        cache_path=str(tmp_path / "cache.json"),
        similarity_threshold=0.55,
    )
    rag.load_or_build_index()

    answer = rag.answer_question("Qual o prazo para devolver um produto?")
    assert answer is not None
    assert answer.source_document == "politica_trocas.md"
    assert answer.score >= 0.55
    assert "politica_trocas.md" in answer.reply


def test_rag_returns_none_when_similarity_below_threshold(
    tmp_path: Path,
    fake_genai_client: FakeGenAIClient,
) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "politica_trocas.md").write_text(
        "# Trocas\n\n## Arrependimento\nPrazo de 7 dias.",
        encoding="utf-8",
    )
    fake_genai_client.models.embed_vectors = {
        "Arrependimento": [1.0, 0.0, 0.0],
        "assunto totalmente diverso": [0.0, 1.0, 0.0],
    }

    rag = KnowledgeBaseRAG(
        client=fake_genai_client,  # type: ignore[arg-type]
        docs_dir=str(docs_dir),
        cache_path=str(tmp_path / "cache.json"),
        similarity_threshold=0.55,
    )
    rag.load_or_build_index()

    answer = rag.answer_question("Pergunta sobre assunto totalmente diverso")
    assert answer is None
