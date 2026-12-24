
from __future__ import annotations

from sqlalchemy.orm import Session

from app.schemas.temporal_inference import (
    TemporalInferenceRequest,
    TemporalInferenceResult,
)

from app.services.temporal_hybrid import (
    infer_hybrid_temporal_relationships,
)

from app.services.temporal_llm import (
    TemporalInferenceProvider,
)

from app.services.temporal_validator import (
    validate_temporal_proposal,
)


ENGINE_VERSION = "temporal-pipeline-v1"


def infer_validated_temporal_relationships(
    db: Session,
    request: TemporalInferenceRequest,
    provider: TemporalInferenceProvider | None = None,
    *,
    enable_llm: bool | None = None,
) -> TemporalInferenceResult:

    result = infer_hybrid_temporal_relationships(
        db,
        request,
        provider=provider,
        enable_llm=enable_llm,
    )

    result.engine_version = ENGINE_VERSION

    if not result.proposals:
        return result

    validated_proposals = []
    validation_results = []

    for proposal in result.proposals:
        validation = validate_temporal_proposal(
            db,
            request,
            proposal,
        )

        validation_results.append(validation)

        validated_proposal = proposal.model_copy(
            update={
                "disposition": validation.disposition,
            }
        )

        validated_proposals.append(
            validated_proposal
        )

        if not validation.accepted:
            for reason in validation.reasons:
                reason_code = reason.value

                if reason_code not in result.abstention_reasons:
                    result.abstention_reasons.append(
                        reason_code
                    )

    result.proposals = validated_proposals
    result.validation_results = validation_results

    return result
