"""Orquestrador central que coordena sessão, roteamento, RAG, tools, guardrails e handoff."""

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

    def _build_history_context(self, session_id: str, limit: int = 4) -> str:
        """Formata últimas mensagens para dar contexto ao roteador de intenções."""
        recent = self.store.get_recent_messages(session_id, limit=limit)
        if not recent:
            return ""
        return "\n".join(f"{msg.role}: {msg.content}" for msg in recent)

    def _trigger_handoff(
        self,
        request: WebhookRequest,
        classification: IntentClassification,
        fallback_count: int,
        start_time: float,
    ) -> WebhookResponse:
        """Promove a sessão para HUMAN_HANDOFF, gera resumo e persiste a resposta."""
        self.store.set_status(request.session_id, "HUMAN_HANDOFF")
        recent_messages = self.store.get_recent_messages(request.session_id, limit=10)
        entities = [classification.extracted_entity] if classification.extracted_entity else []

        summary: HandoffSummary = self.handoff_generator.generate_summary(
            customer_name=request.user_name,
            recent_messages=recent_messages,
            fallback_entities=entities,
            detected_sentiment=classification.sentiment,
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
            ),
        )

    def _handle_fallback(
        self,
        request: WebhookRequest,
        classification: IntentClassification,
        pipeline_used: str,
        reformulate_reply: str,
        start_time: float,
    ) -> WebhookResponse:
        """Incrementa fallback e decide entre pedir reformulação ou acionar handoff."""
        new_fallback_count = self.store.increment_fallback(request.session_id)
        if new_fallback_count >= self.max_fallbacks_before_handoff:
            return self._trigger_handoff(
                request=request,
                classification=classification,
                fallback_count=new_fallback_count,
                start_time=start_time,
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
            ),
        )

    def process_message(self, request: WebhookRequest) -> WebhookResponse:
        """Executa o fluxo completo de atendimento para uma mensagem recebida."""
        start_time = time.perf_counter()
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
        self.store.add_message(request.session_id, "user", request.message)

        classification = self.router.classify(
            message=request.message,
            history_context=history_context,
        )

        if (
            classification.intent in ("RECLAMACAO_CRITICA", "PEDIDO_HUMANO")
            or classification.sentiment == "FRUSTRADO"
        ):
            return self._trigger_handoff(
                request=request,
                classification=classification,
                fallback_count=session.fallback_count,
                start_time=start_time,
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
                ),
            )

        if classification.intent == "DUVIDA_POLITICA":
            rag_answer = self.rag.answer_question(request.message)
            if rag_answer is None:
                return self._handle_fallback(
                    request=request,
                    classification=classification,
                    pipeline_used="RAG",
                    reformulate_reply=RAG_NOT_FOUND_REFORMULATE_REPLY,
                    start_time=start_time,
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
                ),
            )

        if classification.intent == "CONSULTA_TRANSACIONAL":
            reply = self.tools_agent.run(
                session_id=request.session_id,
                message=request.message,
                extracted_entity=classification.extracted_entity,
            )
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
                ),
            )

        return self._handle_fallback(
            request=request,
            classification=classification,
            pipeline_used="GUARDRAIL",
            reformulate_reply=GUARDRAIL_REFORMULATE_REPLY,
            start_time=start_time,
        )
