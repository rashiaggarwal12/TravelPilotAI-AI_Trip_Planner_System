import os
from functools import lru_cache
from typing import Literal, Optional

import httpx
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from utils.config_loader import load_config

load_dotenv()

# Per-role overrides a config entry may set on ChatGroq.
_GROQ_ROLE_KEYS = ("model_name", "max_tokens", "reasoning_effort", "reasoning_format", "temperature")


@lru_cache(maxsize=1)
def _shared_http_clients():
    """One connection pool for every ChatGroq instance. Each instance
    otherwise builds its own clients and TLS context (~2s apiece on
    Windows), which made building the six-role graph take ~12s.
    """
    return httpx.Client(), httpx.AsyncClient()


class ModelLoader:

    def __init__(self, model_provider: Literal["groq", "openai"] = "groq"):

        self.model_provider = model_provider
        self.config = load_config()

    def load_llm(self, role: Optional[str] = None):
        """Builds the chat model, optionally for a named agent role.

        Roles (llm.groq.roles in config.yaml) let each agent use its own
        model. On Groq's free tier every model has a separate tokens-per-
        minute bucket, so spreading roles across models multiplies usable
        throughput without paying for a higher tier.
        """

        if self.model_provider == "groq":

            api_key = os.getenv("GROQ_API_KEY")

            if not api_key:
                raise ValueError(
                    "GROQ_API_KEY not found in environment variables."
                )

            groq_config = self.config["llm"]["groq"]
            settings = {k: groq_config[k] for k in _GROQ_ROLE_KEYS if k in groq_config}

            if role:
                role_config = (groq_config.get("roles") or {}).get(role) or {}
                settings.update({k: role_config[k] for k in _GROQ_ROLE_KEYS if k in role_config})

            http_client, http_async_client = _shared_http_clients()

            return ChatGroq(
                model=settings.pop("model_name"),
                http_client=http_client,
                http_async_client=http_async_client,
                api_key=api_key,
                temperature=settings.pop("temperature", 0.2),
                # The Groq SDK retries 429s itself, sleeping for the
                # server's retry-after, so rate limits become waits.
                max_retries=groq_config.get("max_retries", 2),
                **settings,
            )

        elif self.model_provider == "openai":

            api_key = os.getenv("OPENAI_API_KEY")

            if not api_key:
                raise ValueError(
                    "OPENAI_API_KEY not found in environment variables."
                )

            model_name = self.config["llm"]["openai"]["model_name"]

            return ChatOpenAI(
                model=model_name,
                api_key=api_key,
                temperature=0.2,
            )

        else:

            raise ValueError(
                f"Unsupported model provider: {self.model_provider}"
            )
