"""Modelos Pydantic v2 que definem os contratos de entrada, saída e telemetria."""

from typing import Literal

from pydantic import BaseModel, Field

IntentType = Literal[
    "DUVIDA_POLITICA",
    "CONSULTA_TRANSACIONAL",
    "RECLAMACAO_CRITICA",
    "PEDIDO_HUMANO",
    "SAUDACAO",
    "FORA_DE_ESCOPO",
]


class WebhookRequest(BaseModel):
    """Payload de entrada recebido pelo webhook omnichannel."""

    session_id: str = Field(
        ...,
        min_length=1,
        description="Identificador único da conversa/cliente (ex: telefone)",
    )
    user_name: str = Field(
        default="Cliente",
        description="Nome do usuário",
    )
    message: str = Field(
        ...,
        min_length=1,
        description="Texto enviado pelo usuário",
    )
    message_id: str | None = Field(
        default=None,
        description="Identificador único opcional do evento para garantir idempotência",
    )


class IntentClassification(BaseModel):
    """Saída estruturada do classificador de intenções + guardrails."""

    intent: IntentType
    confidence: float = Field(..., ge=0.0, le=1.0)
    extracted_entity: str | None = Field(
        None,
        description="ID do pedido ou dado relevante extraído",
    )
    sentiment: Literal["POSITIVO", "NEUTRO", "FRUSTRADO"]
    reasoning: str = Field(
        ...,
        description="Breve justificativa da classificação",
    )


class HandoffSummary(BaseModel):
    """Resumo estruturado gerado automaticamente para o atendente humano."""

    customer_name: str
    main_issue: str
    collected_entities: list[str]
    sentiment: str
    suggested_action: str


class TelemetryData(BaseModel):
    """Métricas e rastreabilidade do processamento de cada turno."""

    intent_detected: IntentType
    confidence: float
    pipeline_used: Literal["RULE_BASED", "RAG", "TOOLS", "HANDOFF", "GUARDRAIL"]
    source_document: str | None = None
    fallback_count: int
    handoff_triggered: bool
    latency_ms: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class WebhookResponse(BaseModel):
    """Payload de resposta padronizado retornado pelo webhook."""

    session_id: str
    status: Literal["BOT", "HUMAN_HANDOFF"]
    reply: str
    handoff_summary: HandoffSummary | None = None
    telemetry: TelemetryData


class SessionMessage(BaseModel):
    """Representa uma mensagem armazenada no histórico da sessão."""

    role: Literal["user", "assistant"]
    content: str
    created_at: str


class SessionDetailResponse(BaseModel):
    """Estado completo e histórico de uma sessão consultada via API."""

    session_id: str
    status: Literal["BOT", "HUMAN_HANDOFF"]
    fallback_count: int
    updated_at: str
    messages: list[SessionMessage] = Field(default_factory=list)
