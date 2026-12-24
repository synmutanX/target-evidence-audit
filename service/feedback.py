"""Local feedback-log validation and append helpers for the service."""

from __future__ import annotations

import fcntl
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from service.runtime import Redactor


class FeedbackEvent(BaseModel):
    """Validated feedback event; extra/client-identifying fields are rejected."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    question_category: str | None = None
    claim_index: int = Field(ge=0)
    claim_type: str = Field(min_length=1)
    event: Literal["claim_expanded", "claim_rating"]
    rating: Literal["useful", "not_useful"] | None = None

    @model_validator(mode="after")
    def _validate_rating(self) -> FeedbackEvent:
        if self.event == "claim_rating" and self.rating is None:
            raise ValueError("rating is required when event is claim_rating")
        return self


def append_feedback(
    event: FeedbackEvent | Mapping[str, Any],
    path: str | Path,
    *,
    redactor: Redactor | None = None,
) -> dict[str, Any]:
    """Append one validated, redacted feedback record to a locked JSONL file."""

    validated = (
        event if isinstance(event, FeedbackEvent) else FeedbackEvent.model_validate(event)
    )
    if redactor is None:
        from service.runtime import Redactor

        redactor = Redactor.from_environment()

    question_category = validated.question_category
    record: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "run_id": redactor.redact_text(validated.run_id),
        "question": redactor.redact_text(validated.question),
        "question_category": (
            redactor.redact_text(question_category)
            if isinstance(question_category, str)
            else None
        ),
        "claim_index": validated.claim_index,
        "claim_type": redactor.redact_text(validated.claim_type),
        "event": validated.event,
        "rating": validated.rating,
    }

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    with target.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write(line)
            handle.flush()
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return record
