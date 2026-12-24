import os
from typing import Literal

from pydantic import BaseModel, Field, SecretStr


class Settings(BaseModel):
    llm_enabled: bool = False
    llm_provider: Literal["ollama", "gemini"] = "gemini"
    llm_model: str = ""
    gemini_api_key: SecretStr = SecretStr("")
    allow_external_context: bool = False
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = ""
    ollama_think: bool | None = None
    llm_temperature: float = Field(0.3, ge=0, le=2)
    llm_timeout: float = Field(30, gt=0, le=180)
    llm_max_tokens: int = Field(1024, ge=64, le=8192)
    llm_max_retries: int = Field(2, ge=0, le=5)
    prompt_version: Literal[
        "baseline_v1", "structured_v1", "few_shot_v1", "rag_v1", "refinement_v1"
    ] = "structured_v1"
    context_tokens: int = Field(3000, ge=256, le=16000)
    rag_enabled: bool = False
    rag_top_k: int = Field(3, ge=1, le=10)
    rag_threshold: float = Field(0.32, ge=0, le=1)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    agent_enabled: bool = False
    max_agent_steps: int = Field(6, ge=1, le=12)
    max_tool_calls: int = Field(4, ge=0, le=10)
    memory_enabled: bool = False
    memory_ttl: int = Field(1800, ge=1, le=86400)
    evaluation_enabled: bool = False
    refinement_enabled: bool = False
    max_refinement_steps: int = Field(2, ge=0, le=4)
    quality_threshold: float = Field(0.8, ge=0, le=1)
    request_timeout: float = Field(120, gt=0, le=600)
    json_logs: bool = False
    pricing_model: str = ""
    price_input_per_million: float | None = Field(None, ge=0, allow_inf_nan=False)
    price_output_per_million: float | None = Field(None, ge=0, allow_inf_nan=False)

    @classmethod
    def load(cls):
        # Explicit opt-in avoids accidentally reading a parent project's .env.
        values = {}
        if os.getenv("SONIFIER_LOAD_ENV", "").lower() == "true":
            from dotenv import dotenv_values

            values = dotenv_values(".env", interpolate=False)
        env = {**values, **os.environ}
        return cls(**{k: env[k.upper()] for k in cls.model_fields if k.upper() in env})

    def model_for(self, name):
        return self.ollama_model if name == "ollama" else self.llm_model
