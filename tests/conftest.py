"""Fixtures compartilhadas e mocks determinísticos do SDK google-genai."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.agent.handoff import HandoffGenerator
from app.agent.orchestrator import SmartDeskOrchestrator
from app.agent.rag import DocumentChunk, KnowledgeBaseRAG
from app.agent.router import IntentRouter
from app.agent.tools import ToolsAgent
from app.config import Settings
from app.database.session_store import SessionStore
from app.main import app


class FakeModelsAPI:
    """Stub configurável de `client.models` para testes offline determinísticos."""

    def __init__(self) -> None:
        self.generate_responses: list[Any] = []
        self.embed_vectors: dict[str, list[float]] = {}
        self.generate_calls: list[dict[str, Any]] = []
        self.embed_calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.generate_calls.append(kwargs)
        if not self.generate_responses:
            raise AssertionError("Nenhuma resposta configurada em FakeModelsAPI.generate_responses.")
        next_item = self.generate_responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item(kwargs) if callable(next_item) else next_item

    def _vector_for_text(self, text: str) -> list[float]:
        vector = [0.0, 0.0, 1.0]
        for keyword, candidate in self.embed_vectors.items():
            if keyword.lower() in text.lower():
                vector = candidate
                break
        return vector

    def embed_content(self, **kwargs: Any) -> Any:
        self.embed_calls.append(kwargs)
        contents = kwargs.get("contents", "")
        if isinstance(contents, list):
            embeddings = [
                SimpleNamespace(values=self._vector_for_text(str(item)))
                for item in contents
            ]
        else:
            embeddings = [SimpleNamespace(values=self._vector_for_text(str(contents)))]
        return SimpleNamespace(embeddings=embeddings)


class FakeGenAIClient:
    """Stub simples de `genai.Client`."""

    def __init__(self) -> None:
        self.models = FakeModelsAPI()


@pytest.fixture
def fake_genai_client() -> FakeGenAIClient:
    """Retorna um cliente Gemini falso com fila de respostas controlada."""
    return FakeGenAIClient()


@pytest.fixture
def session_store(tmp_path: Path) -> SessionStore:
    """Cria um `SessionStore` isolado em arquivo temporário por teste."""
    return SessionStore(str(tmp_path / "test_smartdesk.db"))


@pytest.fixture
def test_client_with_mocks(
    tmp_path: Path,
    fake_genai_client: FakeGenAIClient,
) -> tuple[TestClient, FakeGenAIClient, SessionStore, KnowledgeBaseRAG]:
    """Configura `app.state` com SQLite isolado e cliente Gemini mockado."""
    store = SessionStore(str(tmp_path / "webhook_flow.db"))
    rag = KnowledgeBaseRAG(
        client=fake_genai_client,  # type: ignore[arg-type]
        docs_dir="docs",
        cache_path=str(tmp_path / "docs_embeddings.json"),
        similarity_threshold=0.55,
        max_retries=1,
    )
    rag.chunks = [
        DocumentChunk(
            source_document="politica_trocas.md",
            section_title="Direito de Arrependimento (7 Dias)",
            content="Você pode devolver o produto em até 7 dias corridos com lacre intacto.",
            embedding=[1.0, 0.0, 0.0],
        ),
        DocumentChunk(
            source_document="prazos_entrega.md",
            section_title="Prazos Estimados por Região",
            content="Região Sudeste: 2 a 4 dias úteis.",
            embedding=[0.0, 1.0, 0.0],
        ),
    ]

    router = IntentRouter(client=fake_genai_client, max_retries=1)  # type: ignore[arg-type]
    tools_agent = ToolsAgent(client=fake_genai_client, max_retries=1)  # type: ignore[arg-type]
    handoff_generator = HandoffGenerator(client=fake_genai_client, max_retries=1)  # type: ignore[arg-type]

    orchestrator = SmartDeskOrchestrator(
        store=store,
        router=router,
        rag=rag,
        tools_agent=tools_agent,
        handoff_generator=handoff_generator,
        max_fallbacks_before_handoff=2,
    )

    app.state.settings = Settings(app_env="test", webhook_api_key="", webhook_hmac_secret="")
    app.state.store = store
    app.state.rag = rag
    app.state.orchestrator = orchestrator

    with TestClient(app) as client:
        yield client, fake_genai_client, store, rag
