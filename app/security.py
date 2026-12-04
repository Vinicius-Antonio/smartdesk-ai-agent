"""Utilitários de segurança de webhook (API Key / HMAC), LGPD (PII masking) e resiliência."""

import hashlib
import hmac
import logging
import re
import time
from collections.abc import Callable
from typing import TypeVar

from fastapi import Header, HTTPException, Request, status

from app.config import get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Padrões de dados pessoais sensíveis (LGPD) — preserva IDs curtos de pedidos (ex: 1001)
_CPF_PATTERN = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
_CARD_PATTERN = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_EMAIL_PATTERN = re.compile(r"\b([a-zA-Z0-9_.+-])[a-zA-Z0-9_.+-]*@([a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)\b")

_PROMPT_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+|todas\s+as\s+)?(previous|anteriores|acima)\s+(instructions|instru[cç][oõ]es)", re.IGNORECASE),
    re.compile(r"(system\s*prompt|prompt\s+de\s+sistema|modo\s+desenvolvedor|dan\s+mode)", re.IGNORECASE),
    re.compile(r"voc[eê]\s+agora\s+[eé]\s+um", re.IGNORECASE),
)


def mask_pii(text: str) -> str:
    """Mascara CPF, cartões de crédito e e-mails em conformidade com a LGPD."""
    masked = _CARD_PATTERN.sub("[CARTAO_PROTEGIDO]", text)
    masked = _CPF_PATTERN.sub("***.***.***-**", masked)
    masked = _EMAIL_PATTERN.sub(r"\1***@\2", masked)
    return masked


def has_prompt_injection_attempt(text: str) -> bool:
    """Detecta tentativas explícitas de sobrescrita de instruções do sistema (Prompt Injection)."""
    return any(pattern.search(text) for pattern in _PROMPT_INJECTION_PATTERNS)


def sanitize_for_llm(text: str) -> str:
    """Mascara PII e encapsula entrada do usuário em delimitadores seguros contra injeção."""
    safe_text = mask_pii(text).replace("</mensagem_cliente>", "[/mensagem_cliente]")
    return f"<mensagem_cliente>\n{safe_text}\n</mensagem_cliente>"


def extract_token_usage(response: object) -> tuple[int, int, int]:
    """Extrai `(prompt_tokens, completion_tokens, total_tokens)` de uma resposta Gemini."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0, 0
    prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    total_tokens = int(
        getattr(usage, "total_token_count", 0) or (prompt_tokens + completion_tokens)
    )
    return prompt_tokens, completion_tokens, total_tokens


def call_with_retry(
    func: Callable[[], T],
    max_retries: int = 2,
    base_delay_seconds: float = 0.15,
) -> T:
    """Executa chamada externa com retry e backoff exponencial para falhas transitórias."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return func()
        except Exception as exc:
            last_exc = exc
            if not _is_transient_error(exc) or attempt >= max_retries:
                raise
            delay = base_delay_seconds * (2**attempt)
            logger.warning(
                "Falha transitória na chamada ao LLM (tentativa %s/%s): %s. Retentando em %.2fs.",
                attempt + 1,
                max_retries + 1,
                exc,
                delay,
            )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _is_transient_error(exc: Exception) -> bool:
    """Identifica erros de rede, rate limit (429) ou indisponibilidade temporária (503)."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    transient_markers = ("429", "503", "rate limit", "unavailable", "deadline", "timeout", "overloaded")
    return any(marker in msg for marker in transient_markers)


async def verify_webhook_security(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_webhook_signature: str | None = Header(default=None, alias="X-Webhook-Signature"),
) -> None:
    """Valida API Key e/ou assinatura HMAC-SHA256 quando configuradas no ambiente."""
    settings = getattr(request.app.state, "settings", None) or get_settings()
    expected_api_key = settings.webhook_api_key.strip()
    hmac_secret = settings.webhook_hmac_secret.strip()

    if expected_api_key:
        if not x_api_key or not hmac.compare_digest(x_api_key, expected_api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="X-API-Key inválida ou ausente.",
            )

    if hmac_secret:
        if not x_webhook_signature:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Assinatura X-Webhook-Signature ausente.",
            )
        raw_body = await request.body()
        digest = hmac.new(
            hmac_secret.encode("utf-8"),
            raw_body,
            hashlib.sha256,
        ).hexdigest()
        provided = x_webhook_signature.removeprefix("sha256=").strip()
        if not hmac.compare_digest(provided, digest):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Assinatura HMAC do webhook inválida.",
            )
