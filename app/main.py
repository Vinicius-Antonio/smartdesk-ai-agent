"""Aplicação FastAPI assíncrona do Orquestrador Conversacional SmartDesk AI Agent."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from google import genai

from app.agent.handoff import HandoffGenerator
from app.agent.orchestrator import SmartDeskOrchestrator
from app.agent.rag import KnowledgeBaseRAG
from app.agent.router import IntentRouter
from app.agent.tools import ToolsAgent
from app.config import Settings, get_settings
from app.database.session_store import SessionStore
from app.schemas.chat import SessionDetailResponse, WebhookRequest, WebhookResponse
from app.security import verify_webhook_security

logger = logging.getLogger(__name__)


def build_orchestrator(settings: Settings) -> tuple[SessionStore, KnowledgeBaseRAG, SmartDeskOrchestrator]:
    """Constrói e conecta as dependências do orquestrador a partir das configurações."""
    store = SessionStore(settings.database_path)
    api_key = settings.gemini_api_key.strip()
    has_valid_key = bool(api_key and api_key != "your_gemini_api_key_here")
    client = genai.Client(api_key=api_key) if has_valid_key else None

    rag = KnowledgeBaseRAG(
        client=client,
        docs_dir=settings.docs_dir,
        cache_path=settings.embeddings_cache_path,
        generation_model=settings.gemini_model,
        embedding_model=settings.gemini_embedding_model,
        similarity_threshold=settings.rag_similarity_threshold,
        max_retries=settings.llm_max_retries,
    )

    if settings.app_env != "test":
        try:
            indexed_count = rag.load_or_build_index()
            logger.info("Índice RAG carregado com %s trechos.", indexed_count)
        except Exception as exc:
            logger.warning("Falha ao inicializar índice RAG no startup: %s", exc)

    router = IntentRouter(
        client=client,  # type: ignore[arg-type]
        model=settings.gemini_model,
        max_retries=settings.llm_max_retries,
    )
    tools_agent = ToolsAgent(
        client=client,  # type: ignore[arg-type]
        model=settings.gemini_model,
        max_retries=settings.llm_max_retries,
    )
    handoff_generator = HandoffGenerator(
        client=client,  # type: ignore[arg-type]
        model=settings.gemini_model,
        max_retries=settings.llm_max_retries,
    )

    orchestrator = SmartDeskOrchestrator(
        store=store,
        router=router,
        rag=rag,
        tools_agent=tools_agent,
        handoff_generator=handoff_generator,
        max_fallbacks_before_handoff=settings.max_fallbacks_before_handoff,
    )
    return store, rag, orchestrator


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Inicializa recursos compartilhados na subida da aplicação FastAPI."""
    settings = get_settings()
    if not hasattr(app.state, "settings"):
        app.state.settings = settings
    if not hasattr(app.state, "orchestrator"):
        store, rag, orchestrator = await asyncio.to_thread(build_orchestrator, settings)
        app.state.store = store
        app.state.rag = rag
        app.state.orchestrator = orchestrator
    yield


app = FastAPI(
    title="SmartDesk AI Agent",
    description="Orquestrador de Atendimento Conversacional Omnichannel com FastAPI e Google Gemini",
    version="0.2.0",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Captura exceções não tratadas e retorna erro estruturado sem expor stack trace."""
    logger.exception("Erro interno não tratado em %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": "Erro interno ao processar a solicitação.",
            "path": request.url.path,
        },
    )


@app.get("/health", tags=["Operação"])
async def health_check(request: Request) -> dict[str, Any]:
    """Verifica saúde da API, conectividade SQLite e status da base RAG."""
    store: SessionStore = request.app.state.store
    rag: KnowledgeBaseRAG = request.app.state.rag
    db_ok = await asyncio.to_thread(store.ping)
    return {
        "status": "ok",
        "database": "ok" if db_ok else "error",
        "rag_chunks_loaded": len(rag.chunks),
    }


@app.post(
    "/webhook/message",
    response_model=WebhookResponse,
    dependencies=[Depends(verify_webhook_security)],
    tags=["Webhook"],
)
async def receive_webhook_message(
    payload: WebhookRequest,
    request: Request,
) -> WebhookResponse:
    """Recebe mensagem do canal omnichannel e executa um turno de orquestração."""
    orchestrator: SmartDeskOrchestrator = request.app.state.orchestrator
    return await orchestrator.process_message_async(payload)


@app.get(
    "/sessions/{session_id}",
    response_model=SessionDetailResponse,
    dependencies=[Depends(verify_webhook_security)],
    tags=["Sessões"],
)
async def get_session_details(session_id: str, request: Request) -> SessionDetailResponse:
    """Consulta o estado atual e o histórico completo de uma sessão."""
    store: SessionStore = request.app.state.store
    session = await asyncio.to_thread(store.get_session, session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sessão '{session_id}' não encontrada.",
        )

    messages = await asyncio.to_thread(store.get_recent_messages, session_id, 100)
    return SessionDetailResponse(
        session_id=session.session_id,
        status=session.status,
        fallback_count=session.fallback_count,
        updated_at=session.updated_at,
        messages=messages,
    )


@app.post(
    "/sessions/{session_id}/reset",
    response_model=SessionDetailResponse,
    dependencies=[Depends(verify_webhook_security)],
    tags=["Sessões"],
)
async def reset_session_state(session_id: str, request: Request) -> SessionDetailResponse:
    """Reinicia a sessão para status `BOT`, zerando fallbacks e limpando o histórico."""
    store: SessionStore = request.app.state.store
    session = await asyncio.to_thread(store.reset_session, session_id)
    return SessionDetailResponse(
        session_id=session.session_id,
        status=session.status,
        fallback_count=session.fallback_count,
        updated_at=session.updated_at,
        messages=[],
    )
