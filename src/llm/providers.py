"""SDK clients are scoped to one workflow, including its repairs and retries."""

import time
from dataclasses import dataclass
from functools import cached_property
from typing import Protocol
from urllib.parse import urlparse


@dataclass
class Reply:
    text: str = ""
    calls: tuple = ()
    inputs: int | None = None
    outputs: int | None = None


class Provider(Protocol):
    def health(self) -> bool: ...
    def generate(self, system: str, data: str, schema=None, tools=None) -> Reply: ...


class Gemini:
    def __init__(self, c):
        self.c = c
        if not (
            c.allow_external_context
            and c.gemini_api_key.get_secret_value()
            and c.llm_model
        ):
            raise ValueError("Gemini disabled or incomplete")

    @cached_property
    def client(self):
        from google import genai

        return genai.Client(
            api_key=self.c.gemini_api_key.get_secret_value(),
            http_options={
                "timeout": int(1000 * self.c.llm_timeout),
                "retry_options": {"attempts": 1},
            },
        )

    def close(self):
        if "client" in self.__dict__:
            self.client.close()

    def health(self):
        return bool(self.client.models.get(model=self.c.llm_model))

    def generate(self, system, data, schema=None, tools=None):
        cfg = {
            "system_instruction": system,
            "temperature": self.c.llm_temperature,
            "max_output_tokens": self.c.llm_max_tokens,
        }
        if schema:
            cfg.update(
                response_mime_type="application/json", response_json_schema=schema
            )
        if tools:
            cfg.update(
                tools=[
                    {
                        "function_declarations": [
                            {
                                "name": t["name"],
                                "description": t["description"],
                                "parameters_json_schema": t["parameters"],
                            }
                            for t in tools
                        ]
                    }
                ],
                automatic_function_calling={"disable": True},
            )
        r = self.client.models.generate_content(
            model=self.c.llm_model, contents=data, config=cfg
        )
        u = r.usage_metadata
        calls = tuple((f.name, dict(f.args or {})) for f in r.function_calls or [])
        return Reply(
            "" if calls else r.text or "",
            calls,
            getattr(u, "prompt_token_count", None),
            getattr(u, "candidates_token_count", None),
        )


class Ollama:
    def __init__(self, c):
        self.c = c
        url = urlparse(c.ollama_base_url)
        if (
            not c.ollama_model
            or url.hostname not in ("localhost", "127.0.0.1", "::1")
            or url.scheme not in ("http", "https")
            or url.username
        ):
            raise ValueError("Local Ollama model required")

    @cached_property
    def client(self):
        from ollama import Client

        return Client(
            host=self.c.ollama_base_url,
            timeout=self.c.llm_timeout,
            trust_env=False,
            follow_redirects=False,
        )

    def health(self):
        return bool(self.client.show(self.c.ollama_model))

    def generate(self, system, data, schema=None, tools=None):
        options = {
            "temperature": self.c.llm_temperature,
            "num_predict": self.c.llm_max_tokens,
        }
        r = self.client.chat(
            model=self.c.ollama_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": data},
            ],
            format=schema,
            think=self.c.ollama_think,
            tools=[{"type": "function", "function": t} for t in tools]
            if tools
            else None,
            options=options,
        )
        calls = tuple(
            (t.function.name, dict(t.function.arguments))
            for t in r.message.tool_calls or []
        )
        return Reply(r.message.content or "", calls, r.prompt_eval_count, r.eval_count)


def provider(name, c):
    return {"gemini": Gemini, "ollama": Ollama}[name](c)


def invoke(client, c, metrics, *args, **kwargs):
    for attempt in range(c.llm_max_retries + 1):
        start = time.perf_counter()
        try:
            r = client.generate(*args, **kwargs)
            for key, n in [("input_tokens", r.inputs), ("output_tokens", r.outputs)]:
                if n is not None:
                    metrics[key] = metrics.get(key, 0) + n
            return r
        except Exception as exc:
            try:
                import httpx

                transient = (TimeoutError, httpx.TransportError, ConnectionError)
            except ImportError:
                transient = (TimeoutError, ConnectionError)
            status = getattr(exc, "status_code", getattr(exc, "code", None))
            if attempt >= c.llm_max_retries or not (
                isinstance(exc, transient) or status in (408, 429, 500, 502, 503, 504)
            ):
                raise
            metrics["retries"] += 1
        finally:
            metrics["llm_ms"] += (time.perf_counter() - start) * 1000
        time.sleep(0.25 * 2**attempt)
