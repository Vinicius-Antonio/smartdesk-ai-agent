"""Simulação de ERP/CRM para consulta de pedidos e abertura de tickets de suporte."""

import random
import re
from datetime import UTC, datetime
from typing import Any

MOCK_ORDERS: dict[str, dict[str, Any]] = {
    "1001": {
        "order_id": "1001",
        "status": "Em trânsito",
        "transportadora": "Loggi",
        "previsao_entrega": "08/12/2026",
        "item": "Teclado Mecânico",
    },
    "1002": {
        "order_id": "1002",
        "status": "Entregue",
        "data_entrega": "01/12/2026",
        "item": "Monitor 27",
    },
    "1003": {
        "order_id": "1003",
        "status": "Aguardando pagamento",
        "item": "Mouse Sem Fio",
    },
}


def _normalize_order_id(order_id: str) -> str:
    """Remove prefixos comuns (como '#' ou espaços) para localizar o ID do pedido."""
    cleaned = order_id.strip()
    match = re.search(r"\d+", cleaned)
    return match.group(0) if match else cleaned


def get_order_status(order_id: str) -> dict[str, Any]:
    """Consulta o status de um pedido no ERP simulado.

    Args:
        order_id: Número identificador do pedido (ex.: "1001" ou "#1001").

    Returns:
        Dicionário com os detalhes do pedido ou mensagem de erro caso não exista.
    """
    normalized_id = _normalize_order_id(order_id)
    order = MOCK_ORDERS.get(normalized_id)
    if order is None:
        return {"error": "Pedido não encontrado", "order_id": normalized_id}
    return dict(order)


def create_support_ticket(session_id: str, reason: str) -> dict[str, Any]:
    """Cria um ticket de suporte interno vinculado à sessão do cliente.

    Args:
        session_id: Identificador único da conversa do cliente.
        reason: Motivo resumido da solicitação ou ocorrência.

    Returns:
        Dicionário contendo protocolo gerado, status e data de abertura.
    """
    protocol_number = random.randint(1000, 9999)
    protocol = f"TKT-{protocol_number}"
    return {
        "protocol": protocol,
        "session_id": session_id,
        "reason": reason.strip(),
        "status": "Aberto",
        "created_at": datetime.now(UTC).isoformat(),
        "message": f"Ticket {protocol} aberto com sucesso para análise da equipe.",
    }
