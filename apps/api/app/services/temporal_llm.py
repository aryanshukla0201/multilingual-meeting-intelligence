
from __future__ import annotations

import json

from abc import ABC, abstractmethod
from pathlib import Path

import httpx

from app.settings import settings

from app.schemas.temporal_inference import (
    LLMTemporalInferenceOutput,
    TemporalCandidate,
    TemporalEventSnapshot,
)


class TemporalInferenceProviderError(RuntimeError):
    pass


class TemporalInferenceProvider(ABC):
    name: str

    @abstractmethod
    def infer(
        self,
        source: TemporalEventSnapshot,
        candidates: list[TemporalCandidate],
    ) -> LLMTemporalInferenceOutput:
        raise NotImplementedError


class OpenAICompatibleTemporalInferenceProvider(
    TemporalInferenceProvider
):
    name = "openai-compatible"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        timeout: int | None = None,
    ) -> None:
        self.model_name = (
            model
            if model is not None
            else settings.temporal_inference_model
        )

        self.base_url = (
            base_url
            or settings.llm_base_url
            or "http://localhost:11434/v1"
        ).rstrip("/")

        self.api_key = (
            api_key
            if api_key is not None
            else settings.llm_api_key
        )

        self.temperature = (
            temperature
            if temperature is not None
            else settings.temporal_inference_temperature
        )

        self.timeout = (
            timeout
            if timeout is not None
            else settings.temporal_inference_timeout
        )

    def infer(
        self,
        source: TemporalEventSnapshot,
        candidates: list[TemporalCandidate],
    ) -> LLMTemporalInferenceOutput:
        if not candidates:
            return LLMTemporalInferenceOutput(
                proposal=None,
                abstention_reason="NO_HISTORICAL_CANDIDATES",
            )

        if not self.model_name.strip():
            raise TemporalInferenceProviderError(
                "TEMPORAL_INFERENCE_MODEL is not configured"
            )

        candidate_ids = {
            candidate.event.event_id
            for candidate in candidates
        }

        if source.event_id in candidate_ids:
            raise TemporalInferenceProviderError(
                "Source event cannot be a historical candidate"
            )

        if len(candidate_ids) != len(candidates):
            raise TemporalInferenceProviderError(
                "Duplicate historical candidate IDs"
            )

        prompt_path = (
            Path(__file__).resolve().parents[1]
            / "prompts"
            / "temporal_inference_v1.txt"
        )

        user_payload = {
            "source_event": source.model_dump(
                mode="json"
            ),
            "historical_candidates": [
                candidate.model_dump(mode="json")
                for candidate in candidates
            ],
        }

        headers = {}

        if self.api_key:
            headers["Authorization"] = (
                f"Bearer {self.api_key}"
            )

        try:
            system_prompt = prompt_path.read_text(
                encoding="utf-8"
            )

            response = httpx.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json={
                    "model": self.model_name,
                    "temperature": self.temperature,
                    "response_format": {
                        "type": "json_object"
                    },
                    "messages": [
                        {
                            "role": "system",
                            "content": system_prompt,
                        },
                        {
                            "role": "user",
                            "content": json.dumps(
                                user_payload,
                                ensure_ascii=False,
                            ),
                        },
                    ],
                },
                timeout=self.timeout,
            )

            response.raise_for_status()

            content = response.json()[
                "choices"
            ][0]["message"]["content"]

            if not isinstance(content, str):
                raise TemporalInferenceProviderError(
                    "LLM response content must be a string"
                )

            output = (
                LLMTemporalInferenceOutput
                .model_validate_json(content)
            )

            if output.proposal is not None:
                target_id = (
                    output.proposal.target_event_id
                )

                if target_id not in candidate_ids:
                    raise TemporalInferenceProviderError(
                        "LLM selected an unknown historical candidate"
                    )

                if target_id == source.event_id:
                    raise TemporalInferenceProviderError(
                        "LLM proposed a self-reference"
                    )

            return output

        except TemporalInferenceProviderError:
            raise

        except (
            httpx.HTTPError,
            OSError,
            KeyError,
            IndexError,
            TypeError,
            ValueError,
        ) as exc:
            raise TemporalInferenceProviderError(
                "LLM temporal inference failed"
            ) from exc


def create_temporal_inference_provider(
) -> TemporalInferenceProvider:
    provider = (
        settings.temporal_inference_provider
        .strip()
        .lower()
    )

    if provider in {
        "openai-compatible",
        "openai",
        "local",
    }:
        return OpenAICompatibleTemporalInferenceProvider()

    raise TemporalInferenceProviderError(
        f"Unsupported temporal inference provider: {provider}"
    )
