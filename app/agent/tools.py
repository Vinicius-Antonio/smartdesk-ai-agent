"""Pipeline de ferramentas (Function Calling) conectado ao ERP simulado."""

import json
from typing import Any

from google import genai
from google.genai import types

from app.services.mock_erp import create_support_ticket, get_order_status

TOOLS_SYSTEM_PROMPT = (
    "Você é um assistente de atendimento transacional de e-commerce. "
    "Use as ferramentas disponíveis para consultar pedidos ou abrir tickets de suporte. "
    "Nunca invente informações de pedidos; baseie-se estritamente no JSON retornado pela ferramenta. "
    "Se um pedido não for encontrado, informe educadamente e peça para o cliente conferir o número."
)


class ToolsAgent:
    """Executa consultas transacionais no `mock_erp` via Gemini Function Calling."""

    def __init__(self, client: genai.Client, model: str = "gemini-2.5-flash") -> None:
        self.client = client
        self.model = model

    def run(
        self,
        session_id: str,
        message: str,
        extracted_entity: str | None = None,
    ) -> str:
        """Processa uma solicitação transacional invocando ferramentas quando necessário."""

        def consultar_status_pedido(order_id: str) -> dict[str, Any]:
            """Consulta o status de entrega e detalhes de um pedido no ERP."""
            return get_order_status(order_id)

        def abrir_ticket_suporte(reason: str) -> dict[str, Any]:
            """Abre um ticket de suporte interno para a sessão atual do cliente."""
            return create_support_ticket(session_id=session_id, reason=reason)

        tool_registry = {
            "consultar_status_pedido": consultar_status_pedido,
            "abrir_ticket_suporte": abrir_ticket_suporte,
        }

        prompt = f"Sessão: {session_id}\nSolicitação do cliente: {message}"
        if extracted_entity:
            prompt += f"\nEntidade extraída pelo roteador: {extracted_entity}"

        config = types.GenerateContentConfig(
            system_instruction=TOOLS_SYSTEM_PROMPT,
            temperature=0.0,
            tools=[consultar_status_pedido, abrir_ticket_suporte],
        )

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )

        function_calls = getattr(response, "function_calls", None) or []
        if not function_calls:
            return (response.text or "").strip()

        tool_results: list[dict[str, Any]] = []
        for call in function_calls:
            fn = tool_registry.get(call.name)
            args = dict(call.args or {})
            if fn is not None:
                result = fn(**args)
            else:
                result = {"error": f"Ferramenta desconhecida: {call.name}"}
            tool_results.append({"tool": call.name, "args": args, "result": result})

        synthesis_prompt = (
            f"Solicitação original do cliente: {message}\n"
            f"Resultado retornado pelo sistema ERP:\n"
            f"{json.dumps(tool_results, ensure_ascii=False, indent=2)}\n\n"
            "Redija uma resposta clara, cordial e objetiva em português com base apenas nos dados acima."
        )
        final_response = self.client.models.generate_content(
            model=self.model,
            contents=synthesis_prompt,
            config=types.GenerateContentConfig(
                system_instruction=TOOLS_SYSTEM_PROMPT,
                temperature=0.1,
            ),
        )
        return (final_response.text or "").strip()
