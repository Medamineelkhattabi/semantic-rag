"""Central configuration.

Every knob that affects a retrieval pipeline lives here so that the Basic and
Semantic pipelines can be shown to run under provably identical settings
(same LLM, same embedding model, same corpus).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent

#: Model names with this prefix come from ``scripts/fixture_model_server.py``.
#: Anything produced with them is labelled as test output, not as a result.
FIXTURE_MODEL_PREFIX = "test-fixture"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", BACKEND_ROOT / ".env"),
        # utf-8-sig also accepts files that Windows editors start with a BOM.
        env_file_encoding="utf-8-sig",
        extra="ignore",
        # A start-up error must name the bad setting without printing values:
        # the input holds the API key.
        hide_input_in_errors=True,
    )

    # ------------------------------------------------------------------
    # LLM provider (OpenAI-compatible gateway)
    # ------------------------------------------------------------------
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "not-used-by-this-gateway"

    #: Model used to synthesise the final answer. Shared by BOTH pipelines.
    llm_model: str = "qwen3-coder:30b"
    #: Model used for entity/relationship extraction (Semantic RAG ingest only).
    llm_extraction_model: str = "qwen3-coder:30b"
    #: Embedding model. Shared by BOTH pipelines.
    embedding_model: str = "bge-m3:latest"

    # ------------------------------------------------------------------
    # Embedding provider — configured independently of chat on purpose.
    #
    # Many chat APIs serve no embedding model at all, so pinning embeddings to
    # the chat endpoint would make them unusable. Set EMBEDDING_PROVIDER=local
    # to run fastembed in-process with no API key, or point EMBEDDING_BASE_URL
    # at a different provider.
    # ------------------------------------------------------------------
    #: "api" (OpenAI-compatible endpoint) or "local" (fastembed, no key).
    embedding_provider: str = "api"
    #: Defaults to llm_base_url when blank.
    embedding_base_url: str = ""
    #: Defaults to llm_api_key when blank.
    embedding_api_key: str = ""
    #: Model used when embedding_provider="local".
    local_embedding_model: str = "BAAI/bge-small-en-v1.5"
    #: Where fastembed keeps downloaded models. Defaults to FASTEMBED_CACHE_PATH
    #: (fastembed's own variable) when set, else <cache_dir>/models.
    fastembed_cache_dir: Optional[Path] = None

    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    #: Enumeration answers ('which risks reach Titan?') run long once the
    #: context carries several chains. At 900 they were truncated mid-table,
    #: which scored as a retrieval failure when retrieval had actually worked.
    llm_max_tokens: int = Field(default=2000, ge=1)
    llm_timeout: float = Field(default=180.0, gt=0)

    #: Shared gateways reject bursts with 429/503 ("maximum pending requests
    #: exceeded"). A benchmark run issues dozens of calls back to back, so
    #: transient rejections are retried rather than failing the question.
    llm_max_retries: int = Field(default=5, ge=0, le=20)
    llm_retry_base_delay: float = Field(default=2.0, ge=0)

    # Cloudflare Access service-token headers, if the gateway sits behind one.
    cf_access_client_id: str = ""
    cf_access_client_secret: str = ""

    #: Sent as User-Agent on every gateway request.
    #: Some WAFs (Cloudflare Access rules, for one) reject the OpenAI SDK's
    #: default "OpenAI/Python x.y.z" agent outright with
    #: a 403, which surfaces as PermissionDeniedError and silently degrades
    #: extraction to the regex fallback. Overriding it keeps the SDK usable.
    llm_user_agent: str = "rag-intelligence-lab/1.0"

    # ------------------------------------------------------------------
    # Retrieval settings
    # ------------------------------------------------------------------
    chunk_size: int = Field(default=700, ge=50)  # characters
    chunk_overlap: int = Field(default=120, ge=0)  # characters
    top_k: int = Field(default=5, ge=1, le=100)  # chunks retrieved by Basic RAG

    #: Max hops the graph walker expands from a seed entity.
    #: The headline supply-chain question is a 4-hop chain
    #: (Project -> Component -> Supplier -> Contract -> Risk), and asking who
    #: owns that risk is a 5th hop — so the default must be at least 5.
    graph_max_hops: int = Field(default=5, ge=1, le=10)
    #: Max seed entities linked from a single question.
    graph_max_seeds: int = Field(default=6, ge=1, le=50)
    #: Entity-linking similarity floor (cosine).
    entity_link_threshold: float = Field(default=0.45, ge=-1.0, le=1.0)

    #: A benchmark stops after this many failed model calls in a row, so an
    #: outage does not take the full retry time of every question. 0 disables it.
    benchmark_max_consecutive_failures: int = Field(default=6, ge=0)

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    documents_dir: Path = BACKEND_ROOT / "data" / "documents"
    cache_dir: Path = BACKEND_ROOT / "cache"

    #: When true, entity/relationship extraction falls back to a deterministic
    #: rule-based extractor if the LLM is unreachable, so the demo still boots.
    allow_extraction_fallback: bool = True

    cors_origins: str = "*"

    # ------------------------------------------------------------------
    @field_validator("embedding_provider")
    @classmethod
    def _known_provider(cls, value: str) -> str:
        provider = value.strip().lower()
        if provider not in ("api", "local"):
            raise ValueError("EMBEDDING_PROVIDER must be 'api' or 'local'")
        return provider

    @field_validator(
        "llm_api_key", "embedding_api_key",
        "cf_access_client_id", "cf_access_client_secret",
    )
    @classmethod
    def _header_safe(cls, value: str) -> str:
        # A key read from a file often ends in a newline. HTTP libraries reject
        # such a header with an error that quotes it, key included, in a form
        # redaction cannot recognise.
        value = value.strip()
        if value and not (value.isascii() and value.isprintable()):
            raise ValueError("API keys and tokens must be printable ASCII")
        return value

    @field_validator("llm_base_url", "embedding_base_url")
    @classmethod
    def _http_url(cls, value: str) -> str:
        value = value.strip()
        if value:
            parts = urlsplit(value)
            if parts.scheme not in ("http", "https") or not parts.netloc:
                raise ValueError("base URLs must start with http:// or https://")
        return value

    @field_validator("llm_base_url")
    @classmethod
    def _llm_url_required(cls, value: str) -> str:
        if not value:
            raise ValueError("LLM_BASE_URL must not be empty")
        return value

    @model_validator(mode="after")
    def _overlap_below_size(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    # ------------------------------------------------------------------
    @property
    def effective_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.llm_base_url

    @property
    def effective_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.llm_api_key

    @property
    def effective_fastembed_cache_dir(self) -> Path:
        if self.fastembed_cache_dir:
            return self.fastembed_cache_dir
        shared = os.environ.get("FASTEMBED_CACHE_PATH")
        return Path(shared) if shared else self.cache_dir / "models"

    @property
    def active_embedding_model(self) -> str:
        """The embedding model actually in use, for status reporting."""
        if self.embedding_provider == "local":
            return f"local:{self.local_embedding_model}"
        return self.embedding_model

    @property
    def cors_origin_list(self) -> List[str]:
        origins = (origin.strip() for origin in self.cors_origins.split(","))
        return [origin for origin in origins if origin]

    @property
    def public_llm_base_url(self) -> str:
        """The chat endpoint without credentials or query, safe to show."""
        parts = urlsplit(self.llm_base_url)
        host = parts.netloc.rsplit("@", 1)[-1]
        return urlunsplit((parts.scheme, host, parts.path, "", ""))

    @property
    def uses_fixture_model(self) -> bool:
        return any(
            name.startswith(FIXTURE_MODEL_PREFIX)
            for name in (self.llm_model, self.llm_extraction_model)
        )

    @property
    def extra_headers(self) -> Dict[str, str]:
        """Headers appended to every gateway request."""
        headers: Dict[str, str] = {}
        if self.llm_user_agent:
            headers["User-Agent"] = self.llm_user_agent
        if self.cf_access_client_id:
            headers["CF-Access-Client-Id"] = self.cf_access_client_id
        if self.cf_access_client_secret:
            headers["CF-Access-Client-Secret"] = self.cf_access_client_secret
        return headers

    def redact(self, text: str) -> str:
        """``text`` with every configured credential blanked out."""
        secrets = [
            self.llm_api_key,
            self.embedding_api_key,
            self.cf_access_client_secret,
            self.cf_access_client_id,
        ]
        for url in (self.llm_base_url, self.embedding_base_url):
            netloc = urlsplit(url).netloc
            if "@" in netloc:
                secrets.append(netloc.rsplit("@", 1)[0])
        for secret in secrets:
            # Very short values are placeholders, and replacing them would
            # mangle ordinary words.
            if secret and len(secret) >= 8:
                text = text.replace(secret, "[redacted]")
        return text


settings = Settings()
settings.cache_dir.mkdir(parents=True, exist_ok=True)
