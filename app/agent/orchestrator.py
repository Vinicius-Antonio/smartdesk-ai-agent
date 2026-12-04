"""Orquestrador central resiliente com lock por sessão, idempotência, LGPD e telemetria."""

import asyncio
import logging
import threading
import time

from app.agent.handoff import HandoffGenerator
from app.agent.rag import KnowledgeBaseRAG
from app.agent.router import IntentRouter
from app.agent.tools import ToolsAgent
from app.database.session_store import SessionStore
from app.schemas.chat import (
    HandoffSummary,
    IntentClassification,
    TelemetryData,
    WebhookRequest,
    WebhookResponse,
)
from app.security import mask_pii

logger = logging.getLogger(__name__)

HANDOFF_ALREADY_ACTIVE_REPLY = (
    "Seu atendimento já foi transferido para nossa equipe humana. "
    "Por favor, aguarde um instante que um especialista responderá em breve."
)

GREETING_MENU_REPLY = (
    "Olá, {user_name}! Sou o assistente virtual da SmartDesk. Como posso ajudar hoje?\n"
    "Posso auxiliar com:\n"
    "1. Status de pedidos e abertura de chamados (ex.: informe o número do pedido)\n"
    "2. Políticas de troca, devolução, prazos de entrega e formas de pagamento\n"
    "3. Transferência para um atendente humano, se preferir"
)

GUARDRAIL_REFORMULATE_REPLY = (
    "Desculpe, só consigo ajudar com assuntos relacionados à nossa loja, pedidos, "
    "entregas, pagamentos e políticas de troca.\n"
    "Você pode reformular sua dúvida ou informar o número do seu pedido?"
)

RAG_NOT_FOUND_REFORMULATE_REPLY = (
    "Não encontrei essa informação com segurança em nossa base de conhecimento.\n"
    "Poderia reformular sua pergunta com mais detalhes ou informar se deseja falar com um atendente?"
)

HANDOFF_TRIGGERED_REPLY = (
    "Entendi, {user_name}. Estou transferindo seu atendimento para um de nossos "
    "especialistas humanos agora mesmo, junto com o resumo da nossa conversa para agilizar seu suporte."
)

LLM_UNAVAILABLE_HANDOFF_REPLY = (
    "Olá, {user_name}. Nosso assistente automático passa por uma instabilidade momentânea, "
    "por isso já transferi seu atendimento diretamente para um especialista humano dar continuidade."
)


class _TokenCounter:
    """Acumulador simples de tokens consumidos pelas etapas de IA no turno."""

    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    def add(self, usage: tuple[int, int, int]) -> None:
        p, c, t = usage
        self.prompt_tokens += p
        self.completion_tokens += c
        self.total_tokens += t


class SmartDeskOrchestrator:
    """Coordena o fluxo completo por turno de conversa no atendimento omnichannel."""

    def __init__(
        self,
        store: SessionStore,
        router: IntentRouter,
        rag: KnowledgeBaseRAG,
        tools_agent: ToolsAgent,
        handoff_generator: HandoffGenerator,
        max_fallbacks_before_handoff: int = 2,
    ) -> None:
        self.store = store
        self.router = router
        self.rag = rag
        self.tools_agent = tools_agent
        self.handoff_generator = handoff_generator
        self.max_fallbacks_before_handoff = max_fallbacks_before_handoff
        self._locks_guard = threading.Lock()
        self._session_locks: dict[str, threading.RLock] = {}

    def _get_session_lock(self, session_id: str) -> threading.RLock:
        """Retorna lock reentrante dedicado ao `session_id` evitando race conditions."""
        with self._locks_guard:
            lock = self._session_locks.get(session_id)
            if lock is None:
                lock = threading.RLock()
                self._session_locks[session_id] = lock
            return lock

    def _build_history_context(self, session_id: str, limit: int = 6) -> str:
        """Formata últimas mensagens para dar contexto ao roteador e ao agente de tools."""
        recent = self.store.get_recent_messages(session_id, limit=limit)
        if not recent:
            return ""
        return "\n".join(f"{msg.role}: {msg.content}" for msg in recent)

    def _safe_generate_handoff_summary(
        self,
        request: WebhookRequest,
        entities: list[str],
        sentiment: str,
        tokens: _TokenCounter,
        fallback_issue: str = "Atendimento encaminhado para análise humana.",
    ) -> HandoffSummary:
        """Gera resumo estruturado via LLM com fallback determinístico caso a API falhe."""
        recent_messages = self.store.get_recent_messages(request.session_id, limit=10)
        try:
            summary = self.handoff_generator.generate_summary(
                customer_name=request.user_name,
                recent_messages=recent_messages,
                fallback_entities=entities,
                detected_sentiment=sentiment,
            )
            tokens.add(self.handoff_generator.last_usage)
            return summary
        except Exception as exc:
            logger.warning("Falha ao gerar HandoffSummary via LLM; usando fallback local: %s", exc)
            return HandoffSummary(
                customer_name=request.user_name,
                main_issue=fallback_issue,
                collected_entities=entities,
                sentiment=sentiment,
                suggested_action="Assumir conversa imediatamente e verificar histórico recente.",
            )

    def _trigger_handoff(
        self,
        request: WebhookRequest,
        classification: IntentClassification,
        fallback_count: int,
        start_time: float,
        tokens: _TokenCounter,
    ) -> WebhookResponse:
        """Promove a sessão para HUMAN_HANDOFF, gera resumo e persiste a resposta."""
        self.store.set_status(request.session_id, "HUMAN_HANDOFF")
        entities = [classification.extracted_entity] if classification.extracted_entity else []

        summary = self._safe_generate_handoff_summary(
            request=request,
            entities=entities,
            sentiment=classification.sentiment,
            tokens=tokens,
        )

        reply = HANDOFF_TRIGGERED_REPLY.format(user_name=request.user_name)
        self.store.add_message(request.session_id, "assistant", reply)

        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return WebhookResponse(
            session_id=request.session_id,
            status="HUMAN_HANDOFF",
            reply=reply,
            handoff_summary=summary,
            telemetry=TelemetryData(
                intent_detected=classification.intent,
                confidence=classification.confidence,
                pipeline_used="HANDOFF",
                source_document=None,
                fallback_count=fallback_count,
                handoff_triggered=True,
                latency_ms=latency_ms,
                prompt_tokens=tokens.prompt_tokens,
                completion_tokens=tokens.completion_tokens,
                total_tokens=tokens.total_tokens,
            ),
        )

    def _trigger_emergency_handoff(
        self,
        request: WebhookRequest,
        fallback_count: int,
        start_time: float,
        tokens: _TokenCounter,
    ) -> WebhookResponse:
        """Degradação graciosa (Circuit Breaker): transfere ao humano se a API de IA falhar."""
        self.store.set_status(request.session_id, "HUMAN_HANDOFF")
        summary = HandoffSummary(
            customer_name=request.user_name,
            main_issue=(
                f"Indisponibilidade temporária do provedor de IA ao processar: "
                f"'{mask_pii(request.message)[:120]}'"
            ),
            collected_entities=[],
            sentiment="NEUTRO",
            suggested_action="Assumir atendimento humano prioritário devido à falha externa de IA.",
        )
        reply = LLM_UNAVAILABLE_HANDOFF_REPLY.format(user_name=request.user_name)
        self.store.add_message(request.session_id, "assistant", reply)
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return WebhookResponse(
            session_id=request.session_id,
            status="HUMAN_HANDOFF",
            reply=reply,
            handoff_summary=summary,
            telemetry=TelemetryData(
                intent_detected="PEDIDO_HUMANO",
                confidence=0.0,
                pipeline_used="HANDOFF",
                source_document=None,
                fallback_count=fallback_count,
                handoff_triggered=True,
                latency_ms=latency_ms,
                prompt_tokens=tokens.prompt_tokens,
                completion_tokens=tokens.completion_tokens,
                total_tokens=tokens.total_tokens,
            ),
        )

    def _handle_fallback(
        self,
        request: WebhookRequest,
        classification: IntentClassification,
        pipeline_used: str,
        reformulate_reply: str,
        start_time: float,
        tokens: _TokenCounter,
    ) -> WebhookResponse:
        """Incrementa fallback e decide entre pedir reformulação ou acionar handoff."""
        new_fallback_count = self.store.increment_fallback(request.session_id)
        if new_fallback_count >= self.max_fallbacks_before_handoff:
            return self._trigger_handoff(
                request=request,
                classification=classification,
                fallback_count=new_fallback_count,
                start_time=start_time,
                tokens=tokens,
            )

        self.store.add_message(request.session_id, "assistant", reformulate_reply)
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return WebhookResponse(
            session_id=request.session_id,
            status="BOT",
            reply=reformulate_reply,
            handoff_summary=None,
            telemetry=TelemetryData(
                intent_detected=classification.intent,
                confidence=classification.confidence,
                pipeline_used=pipeline_used,  # type: ignore[arg-type]
                source_document=None,
                fallback_count=new_fallback_count,
                handoff_triggered=False,
                latency_ms=latency_ms,
                prompt_tokens=tokens.prompt_tokens,
                completion_tokens=tokens.completion_tokens,
                total_tokens=tokens.total_tokens,
            ),
        )

    def process_message(self, request: WebhookRequest) -> WebhookResponse:
        """Executa o fluxo completo de atendimento com lock por sessão e idempotência."""
        with self._get_session_lock(request.session_id):
            if request.message_id:
                cached = self.store.get_cached_webhook_response(request.message_id)
                if cached is not None:
                    return cached

            response = self._process_message_locked(request)

            if request.message_id:
                self.store.save_webhook_response(
                    message_id=request.message_id,
                    session_id=request.session_id,
                    response=response,
                )
            return response

    async def process_message_async(self, request: WebhookRequest) -> WebhookResponse:
        """Versão assíncrona não-bloqueante para endpoints FastAPI de alta concorrência."""
        return await asyncio.to_thread(self.process_message, request)

    def _process_message_locked(self, request: WebhookRequest) -> WebhookResponse:
        """Núcleo determinístico executado sob lock exclusivo da sessão."""
        start_time = time.perf_counter()
        tokens = _TokenCounter()
        session = self.store.get_or_create_session(request.session_id)

        if session.status == "HUMAN_HANDOFF":
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            return WebhookResponse(
                session_id=request.session_id,
                status="HUMAN_HANDOFF",
                reply=HANDOFF_ALREADY_ACTIVE_REPLY,
                handoff_summary=None,
                telemetry=TelemetryData(
                    intent_detected="PEDIDO_HUMANO",
                    confidence=1.0,
                    pipeline_used="RULE_BASED",
                    source_document=None,
                    fallback_count=session.fallback_count,
                    handoff_triggered=False,
                    latency_ms=latency_ms,
                ),
            )

        history_context = self._build_history_context(request.session_id)
        self.store.add_message(request.session_id, "user", mask_pii(request.message))

        try:
            classification = self.router.classify(
                message=request.message,
                history_context=history_context,
            )
            tokens.add(self.router.last_usage)

            if (
                classification.intent in ("RECLAMACAO_CRITICA", "PEDIDO_HUMANO")
                or classification.sentiment == "FRUSTRADO"
            ):
                return self._trigger_handoff(
                    request=request,
                    classification=classification,
                    fallback_count=session.fallback_count,
                    start_time=start_time,
                    tokens=tokens,
                )

            if classification.intent == "SAUDACAO":
                self.store.reset_fallback(request.session_id)
                reply = GREETING_MENU_REPLY.format(user_name=request.user_name)
                self.store.add_message(request.session_id, "assistant", reply)
                latency_ms = int((time.perf_counter() - start_time) * 1000)
                return WebhookResponse(
                    session_id=request.session_id,
                    status="BOT",
                    reply=reply,
                    handoff_summary=None,
                    telemetry=TelemetryData(
                        intent_detected=classification.intent,
                        confidence=classification.confidence,
                        pipeline_used="RULE_BASED",
                        source_document=None,
                        fallback_count=0,
                        handoff_triggered=False,
                        latency_ms=latency_ms,
                        prompt_tokens=tokens.prompt_tokens,
                        completion_tokens=tokens.completion_tokens,
                        total_tokens=tokens.total_tokens,
                    ),
                )

            if classification.intent == "DUVIDA_POLITICA":
                rag_answer = self.rag.answer_question(request.message)
                tokens.add(self.rag.last_usage)
                if rag_answer is None:
                    return self._handle_fallback(
                        request=request,
                        classification=classification,
                        pipeline_used="RAG",
                        reformulate_reply=RAG_NOT_FOUND_REFORMULATE_REPLY,
                        start_time=start_time,
                        tokens=tokens,
                    )

                self.store.reset_fallback(request.session_id)
                self.store.add_message(request.session_id, "assistant", rag_answer.reply)
                latency_ms = int((time.perf_counter() - start_time) * 1000)
                return WebhookResponse(
                    session_id=request.session_id,
                    status="BOT",
                    reply=rag_answer.reply,
                    handoff_summary=None,
                    telemetry=TelemetryData(
                        intent_detected=classification.intent,
                        confidence=classification.confidence,
                        pipeline_used="RAG",
                        source_document=rag_answer.source_document,
                        fallback_count=0,
                        handoff_triggered=False,
                        latency_ms=latency_ms,
                        prompt_tokens=tokens.prompt_tokens,
                        completion_tokens=tokens.completion_tokens,
                        total_tokens=tokens.total_tokens,
                    ),
                )

            if classification.intent == "CONSULTA_TRANSACIONAL":
                reply = self.tools_agent.run(
                    session_id=request.session_id,
                    message=request.message,
                    extracted_entity=classification.extracted_entity,
                    history_context=history_context,
                )
                tokens.add(self.tools_agent.last_usage)
                self.store.reset_fallback(request.session_id)
                self.store.add_message(request.session_id, "assistant", reply)
                latency_ms = int((time.perf_counter() - start_time) * 1000)
                return WebhookResponse(
                    session_id=request.session_id,
                    status="BOT",
                    reply=reply,
                    handoff_summary=None,
                    telemetry=TelemetryData(
                        intent_detected=classification.intent,
                        confidence=classification.confidence,
                        pipeline_used="TOOLS",
                        source_document=None,
                        fallback_count=0,
                        handoff_triggered=False,
                        latency_ms=latency_ms,
                        prompt_tokens=tokens.prompt_tokens,
                        completion_tokens=tokens.completion_tokens,
                        total_tokens=tokens.total_tokens,
                    ),
                )

            return self._handle_fallback(
                request=request,
                classification=classification,
                pipeline_used="GUARDRAIL",
                reformulate_reply=GUARDRAIL_REFORMULATE_REPLY,
                start_time=start_time,
                tokens=tokens,
            )
        except Exception as exc:
            logger.error(
                "Falha externa de IA na sessão %s; acionando fallback seguro para HUMAN_HANDOFF: %s",
                request.session_id,
                exc,
            )
            return self._trigger_emergency_handoff(
                request=request,
                fallback_count=session.fallback_count,
                start_time=start_time,
                tokens=tokens,
            )
