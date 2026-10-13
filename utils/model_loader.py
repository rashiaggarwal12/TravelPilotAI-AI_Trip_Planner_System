import os
from typing import Literal

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from utils.config_loader import load_config

load_dotenv()


class ModelLoader:

    def __init__(self, model_provider: Literal["groq", "openai"] = "groq"):

        self.model_provider = model_provider
        self.config = load_config()

    def load_llm(self):

        if self.model_provider == "groq":

            api_key = os.getenv("GROQ_API_KEY")

            if not api_key:
                raise ValueError(
                    "GROQ_API_KEY not found in environment variables."
                )

            groq_config = self.config["llm"]["groq"]

            return ChatGroq(
                model=groq_config["model_name"],
                api_key=api_key,
                temperature=0.2,
                max_tokens=groq_config.get("max_tokens"),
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