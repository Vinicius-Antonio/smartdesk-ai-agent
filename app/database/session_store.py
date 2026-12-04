"""Gerenciador SQLite (modo WAL + idempotência) para sessões, fallbacks e histórico."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from app.schemas.chat import SessionMessage, WebhookResponse

SessionStatus = Literal["BOT", "HUMAN_HANDOFF"]


@dataclass(frozen=True)
class SessionRecord:
    """Representação imutável de uma sessão persistida no SQLite."""

    session_id: str
    status: SessionStatus
    fallback_count: int
    updated_at: str


def _utc_now_iso() -> str:
    """Retorna timestamp UTC atual no formato ISO-8601."""
    return datetime.now(UTC).isoformat()


class SessionStore:
    """CRUD em SQLite com modo WAL, busy_timeout e tabela de idempotência de webhooks."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._memory_conn: sqlite3.Connection | None = None
        if db_path == ":memory:":
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Abre conexão SQLite com WAL/busy_timeout e commit/rollback automático."""
        if self._memory_conn is not None:
            conn = self._memory_conn
            should_close = False
        else:
            conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 5000")
            should_close = True
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            if should_close:
                conn.close()

    def init_db(self) -> None:
        """Configura WAL e cria as tabelas `sessions`, `messages` e `processed_webhooks`."""
        with self._connect() as conn:
            if self._memory_conn is None:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'BOT',
                    fallback_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_session_id
                ON messages(session_id, id)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS processed_webhooks (
                    message_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def get_cached_webhook_response(self, message_id: str) -> WebhookResponse | None:
        """Retorna resposta já processada para um `message_id` repetido (idempotência)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response_json FROM processed_webhooks WHERE message_id = ?",
                (message_id,),
            ).fetchone()
            if row is None:
                return None
            return WebhookResponse.model_validate_json(row["response_json"])

    def save_webhook_response(
        self,
        message_id: str,
        session_id: str,
        response: WebhookResponse,
    ) -> None:
        """Registra o resultado de um `message_id` para evitar reprocessamento futuro."""
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO processed_webhooks (message_id, session_id, response_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (message_id, session_id, response.model_dump_json(), now),
            )

    def get_or_create_session(self, session_id: str) -> SessionRecord:
        """Recupera uma sessão existente ou cria uma nova com status `BOT`."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT session_id, status, fallback_count, updated_at FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()

            if row is not None:
                return SessionRecord(
                    session_id=row["session_id"],
                    status=row["status"],
                    fallback_count=row["fallback_count"],
                    updated_at=row["updated_at"],
                )

            now = _utc_now_iso()
            conn.execute(
                """
                INSERT INTO sessions (session_id, status, fallback_count, updated_at)
                VALUES (?, 'BOT', 0, ?)
                """,
                (session_id, now),
            )
            return SessionRecord(
                session_id=session_id,
                status="BOT",
                fallback_count=0,
                updated_at=now,
            )

    def get_session(self, session_id: str) -> SessionRecord | None:
        """Retorna os dados da sessão ou `None` se ela não existir."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT session_id, status, fallback_count, updated_at FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            return SessionRecord(
                session_id=row["session_id"],
                status=row["status"],
                fallback_count=row["fallback_count"],
                updated_at=row["updated_at"],
            )

    def add_message(
        self,
        session_id: str,
        role: Literal["user", "assistant"],
        content: str,
    ) -> None:
        """Persiste uma mensagem no histórico e atualiza o timestamp da sessão."""
        self.get_or_create_session(session_id)
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, content, now),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )

    def get_recent_messages(
        self,
        session_id: str,
        limit: int = 10,
    ) -> list[SessionMessage]:
        """Retorna as últimas `limit` mensagens da sessão em ordem cronológica."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()

        return [
            SessionMessage(
                role=row["role"],
                content=row["content"],
                created_at=row["created_at"],
            )
            for row in reversed(rows)
        ]

    def increment_fallback(self, session_id: str) -> int:
        """Incrementa o contador de fallbacks da sessão e retorna o novo valor."""
        self.get_or_create_session(session_id)
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET fallback_count = fallback_count + 1, updated_at = ?
                WHERE session_id = ?
                """,
                (now, session_id),
            )
            row = conn.execute(
                "SELECT fallback_count FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return int(row["fallback_count"])

    def reset_fallback(self, session_id: str) -> None:
        """Zera o contador de fallbacks após uma interação atendida com sucesso."""
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET fallback_count = 0, updated_at = ?
                WHERE session_id = ?
                """,
                (now, session_id),
            )

    def set_status(self, session_id: str, status: SessionStatus) -> SessionRecord:
        """Atualiza o status da sessão (`BOT` ou `HUMAN_HANDOFF`)."""
        self.get_or_create_session(session_id)
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET status = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (status, now, session_id),
            )
            row = conn.execute(
                "SELECT session_id, status, fallback_count, updated_at FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return SessionRecord(
                session_id=row["session_id"],
                status=row["status"],
                fallback_count=row["fallback_count"],
                updated_at=row["updated_at"],
            )

    def reset_session(self, session_id: str) -> SessionRecord:
        """Reinicia uma sessão para `BOT`, zerando fallbacks e limpando mensagens e idempotência."""
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM processed_webhooks WHERE session_id = ?", (session_id,))
            conn.execute(
                """
                INSERT INTO sessions (session_id, status, fallback_count, updated_at)
                VALUES (?, 'BOT', 0, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    status = 'BOT',
                    fallback_count = 0,
                    updated_at = excluded.updated_at
                """,
                (session_id, now),
            )
            return SessionRecord(
                session_id=session_id,
                status="BOT",
                fallback_count=0,
                updated_at=now,
            )

    def ping(self) -> bool:
        """Verifica conectividade básica com o banco SQLite."""
        with self._connect() as conn:
            conn.execute("SELECT 1").fetchone()
        return True
