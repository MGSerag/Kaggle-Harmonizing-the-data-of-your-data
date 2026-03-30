from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv


load_dotenv()


def _import_genai_sdk():
    try:
        from google import genai as genai_module  # type: ignore
        from google.genai import types as genai_types  # type: ignore

        return genai_module, genai_types
    except ImportError:
        try:
            import google.genai as genai_module  # type: ignore
            from google.genai import types as genai_types  # type: ignore

            return genai_module, genai_types
        except ImportError as exc:
            raise ImportError(
                "Unable to import the google-genai SDK. Activate the project venv and confirm "
                "`google-genai` is installed."
            ) from exc


@dataclass(frozen=True)
class GeminiModelConfig:
    stage1_model: str = "gemini-3.1-pro"
    stage2_model: str = "gemini-3.1-pro"


class GeminiJSONClient:
    def __init__(self, api_key: str | None = None) -> None:
        genai_module, genai_types = _import_genai_sdk()
        resolved_api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        self._genai_types = genai_types
        self._client = genai_module.Client(api_key=resolved_api_key)

    def generate_json(
        self,
        prompt: str,
        model: str,
        description: str,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        config = self._genai_types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
        )
        response = self._client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
        response_text = self._extract_response_text(response)
        return self._parse_json(response_text, description)

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        text = getattr(response, "text", None)
        if text:
            return text.strip()
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            content = getattr(candidates[0], "content", None)
            parts = getattr(content, "parts", None) or []
            joined = "".join(getattr(part, "text", "") for part in parts)
            return joined.strip()
        return ""

    @staticmethod
    def _parse_json(response_text: str, description: str) -> dict[str, Any]:
        cleaned = response_text.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Gemini returned invalid JSON for {description}.") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Gemini returned a non-object JSON payload for {description}.")
        return parsed
