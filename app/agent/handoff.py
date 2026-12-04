"""Gerador de resumo estruturado para transbordo humano (Human Handoff)."""

from google import genai
from google.genai import types

from app.schemas.chat import HandoffSummary, SessionMessage
from app.security import call_with_retry, extract_token_usage, mask_pii

HANDOFF_SYSTEM_PROMPT = (
    "Você é um supervisor de atendimento preparando um resumo executivo para um atendente humano. "
    "Analise o histórico recente da conversa e gere um HandoffSummary preciso em português, "
    "destacando o problema principal, entidades coletadas (como número de pedido), sentimento e próxima ação sugerida."
)


class HandoffGenerator:
    """Gera `HandoffSummary` estruturado a partir das últimas mensagens da sessão."""

    def __init__(
        self,
        client: genai.Client,
        model: str = "gemini-2.5-flash",
        max_retries: int = 2,
    ) -> None:
        self.client = client
        self.model = model
        self.max_retries = max_retries
        self.last_usage: tuple[int, int, int] = (0, 0, 0)

    def generate_summary(
        self,
        customer_name: str,
        recent_messages: list[SessionMessage],
        fallback_entities: list[str] | None = None,
        detected_sentiment: str = "NEUTRO",
    ) -> HandoffSummary:
        """Sintetiza o contexto da conversa para entrega imediata ao atendente humano."""
        self.last_usage = (0, 0, 0)
        transcript = "\n".join(
            f"[{msg.role.upper()}] {mask_pii(msg.content)}"
            for msg in recent_messages
        )
        entities_hint = ", ".join(fallback_entities or []) or "nenhuma"
        prompt = (
            f"Nome do cliente: {customer_name}\n"
            f"Sentimento identificado: {detected_sentiment}\n"
            f"Entidades já identificadas: {entities_hint}\n\n"
            f"Histórico das últimas mensagens:\n{transcript}"
        )

        response = call_with_retry(
            lambda: self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=HANDOFF_SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=HandoffSummary,
                ),
            ),
            max_retries=self.max_retries,
        )
        self.last_usage = extract_token_usage(response)

        if getattr(response, "parsed", None) is not None:
            parsed = response.parsed
            if isinstance(parsed, HandoffSummary):
                return parsed
            return HandoffSummary.model_validate(parsed)

        return HandoffSummary.model_validate_json(response.text)
