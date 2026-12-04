"""Camada de persistência de sessões e histórico em SQLite."""

from app.database.session_store import SessionRecord, SessionStore

__all__ = ["SessionRecord", "SessionStore"]
