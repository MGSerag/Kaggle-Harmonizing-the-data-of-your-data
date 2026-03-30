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
    stage1_model: str = "gemini-3.1-flash-lite-preview"
    stage2_model: str = "gemini-3.1-flash-lite-preview"


@dataclass(frozen=True)
class UsageRecord:
    description: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class GeminiJSONClient:
    def __init__(self, api_key: str | None = None) -> None:
        genai_module, genai_types = _import_genai_sdk()
        resolved_api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        self._genai_types = genai_types
        self._client = genai_module.Client(api_key=resolved_api_key)
        self._usage_records: list[UsageRecord] = []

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
        try:
            response = self._client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Gemini request failed for {description} using model '{model}'. "
                "If this worked in lookup-only evaluation but fails here, this is likely the first live API call, "
                "so verify the active GEMINI_API_KEY in the current shell/session."
            ) from exc
        self._record_usage(response=response, model=model, description=description)
        response_text = self._extract_response_text(response)
        return self._parse_json(response_text, description)

    def _record_usage(self, response: Any, model: str, description: str) -> None:
        usage_metadata = getattr(response, "usage_metadata", None)
        if usage_metadata is None:
            return

        input_tokens = int(
            getattr(usage_metadata, "prompt_token_count", 0)
            or getattr(usage_metadata, "input_token_count", 0)
            or 0
        )
        output_tokens = int(
            getattr(usage_metadata, "candidates_token_count", 0)
            or getattr(usage_metadata, "output_token_count", 0)
            or 0
        )
        total_tokens = int(getattr(usage_metadata, "total_token_count", 0) or (input_tokens + output_tokens))
        estimated_cost_usd = self._estimate_cost_usd(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        self._usage_records.append(
            UsageRecord(
                description=description,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=estimated_cost_usd,
            )
        )

    @staticmethod
    def _estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
        input_rate_per_million = 0.0
        output_rate_per_million = 0.0
        normalized_model = model.lower()

        if "gemini-3.1-flash-lite-preview" in normalized_model:
            input_rate_per_million = 0.25
            output_rate_per_million = 1.5
        elif "gemini-3-flash-preview" in normalized_model:
            input_rate_per_million = 0.5
            output_rate_per_million = 3.0
        elif "gemini-3.1-pro-preview" in normalized_model or "gemini-3.1-pro" in normalized_model:
            if input_tokens <= 200_000:
                input_rate_per_million = 2.0
                output_rate_per_million = 12.0
            else:
                input_rate_per_million = 4.0
                output_rate_per_million = 18.0

        return (
            (input_tokens / 1_000_000.0) * input_rate_per_million
            + (output_tokens / 1_000_000.0) * output_rate_per_million
        )

    def get_usage_report(self) -> dict[str, Any]:
        by_model: dict[str, dict[str, float]] = {}
        total_input_tokens = 0
        total_output_tokens = 0
        total_cost_usd = 0.0

        for record in self._usage_records:
            model_bucket = by_model.setdefault(
                record.model,
                {
                    "requests": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            model_bucket["requests"] += 1
            model_bucket["input_tokens"] += record.input_tokens
            model_bucket["output_tokens"] += record.output_tokens
            model_bucket["total_tokens"] += record.total_tokens
            model_bucket["estimated_cost_usd"] += record.estimated_cost_usd
            total_input_tokens += record.input_tokens
            total_output_tokens += record.output_tokens
            total_cost_usd += record.estimated_cost_usd

        return {
            "requests": len(self._usage_records),
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "total_tokens": total_input_tokens + total_output_tokens,
            "input_mtokens": total_input_tokens / 1_000_000.0,
            "output_mtokens": total_output_tokens / 1_000_000.0,
            "estimated_cost_usd": total_cost_usd,
            "by_model": by_model,
        }

    def format_usage_report(self) -> str:
        report = self.get_usage_report()
        lines = [
            "Gemini usage summary:",
            (
                f"- requests: {report['requests']}"
                f" | input_tokens: {report['input_tokens']}"
                f" | output_tokens: {report['output_tokens']}"
                f" | input_M: {report['input_mtokens']:.6f}"
                f" | output_M: {report['output_mtokens']:.6f}"
                f" | estimated_cost_usd: ${report['estimated_cost_usd']:.6f}"
            ),
        ]
        for model_name, model_report in sorted(report["by_model"].items()):
            lines.append(
                (
                    f"- {model_name}: requests={int(model_report['requests'])}, "
                    f"input_tokens={int(model_report['input_tokens'])}, "
                    f"output_tokens={int(model_report['output_tokens'])}, "
                    f"estimated_cost_usd=${model_report['estimated_cost_usd']:.6f}"
                )
            )
        return "\n".join(lines)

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
