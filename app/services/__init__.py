"""Serviços externos simulados (ERP/CRM) para execução via Function Calling."""

from app.services.mock_erp import (
    MOCK_ORDERS,
    create_support_ticket,
    get_order_status,
)

__all__ = [
    "MOCK_ORDERS",
    "create_support_ticket",
    "get_order_status",
]
