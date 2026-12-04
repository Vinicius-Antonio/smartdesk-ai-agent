"""Configurações centralizadas da aplicação via pydantic-settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Carrega e valida variáveis de ambiente da aplicação."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(
        default="",
        description="Chave da API Google Gemini (google-genai).",
    )
    gemini_model: str = Field(
        default="gemini-2.5-flash",
        description="Modelo principal para classificação, RAG, tools e handoff.",
    )
    gemini_embedding_model: str = Field(
        default="text-embedding-004",
        description="Modelo de embeddings usado na indexação e busca RAG.",
    )
    database_path: str = Field(
        default="smartdesk.db",
        description="Caminho do arquivo SQLite para persistência de sessões.",
    )
    docs_dir: str = Field(
        default="docs",
        description="Diretório contendo os arquivos Markdown da base de conhecimento.",
    )
    embeddings_cache_path: str = Field(
        default="docs_embeddings.json",
        description="Caminho do cache JSON local para embeddings dos documentos.",
    )
    rag_similarity_threshold: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Score mínimo de similaridade de cosseno para considerar trecho válido no RAG.",
    )
    max_fallbacks_before_handoff: int = Field(
        default=2,
        ge=1,
        description="Limite de falhas consecutivas antes do transbordo humano automático.",
    )
    llm_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Quantidade máxima de retentativas para falhas transitórias na API Gemini.",
    )
    webhook_api_key: str = Field(
        default="",
        description="Chave opcional exigida no header X-API-Key das rotas protegidas.",
    )
    webhook_hmac_secret: str = Field(
        default="",
        description="Segredo opcional para validação HMAC-SHA256 no header X-Webhook-Signature.",
    )
    app_env: Literal["development", "production", "test"] = Field(
        default="development",
        description="Ambiente atual de execução.",
    )
    log_level: str = Field(
        default="INFO",
        description="Nível de log da aplicação.",
    )


@lru_cache
def get_settings() -> Settings:
    """Retorna instância singleton das configurações da aplicação."""
    return Settings()
