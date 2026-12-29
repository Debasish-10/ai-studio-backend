from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from typing import Literal, Self

from datetime import datetime, timezone, timedelta

class TravelState(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        strict=True,
    )

    origin: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    destination: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    budget: int | None = Field(
        default=None,
        gt=0,
    )

    duration_days: int | None = Field(
        default=None,
        ge=1,
        le=365,
    )

    travellers: int | None = Field(
        default=None,
        ge=1,
    )

    currency: Literal["INR"] = "INR"

    hotel_preference: Literal[
        "budget",
        "standard",
        "luxury",
    ] | None = None

    @model_validator(mode="after")
    def validate_locations(self) -> Self:

        if self.origin and self.destination:

            if (
                self.origin.casefold()
                == self.destination.casefold()
            ):

                raise ValueError(
                    "Origin and destination must differ."
                )

        return self


class TravelStateUpdate(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        strict=True,
    )

    origin: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    destination: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    budget: int | None = Field(
        default=None,
        gt=0,
    )

    duration_days: int | None = Field(
        default=None,
        ge=1,
        le=365,
    )

    travellers: int | None = Field(
        default=None,
        ge=1,
    )

    hotel_preference: Literal[
        "budget",
        "standard",
        "luxury",
    ] | None = None


class RelativeStateUpdate(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    budget: int | None = None
    duration_days: int | None = None
    travellers: int | None = None

    @model_validator(mode="after")
    def validate_deltas(self):

        for field in self.model_fields_set:

            value = getattr(self, field)

            if value is None or value == 0:
                raise ValueError(
                    f"{field} must be a non-zero integer"
                )

        return self


class StateExtractionResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True
    )

    action: Literal[
        "update",
        "clarify",
        "no_change"
    ]

    update: TravelStateUpdate

    relative_update: RelativeStateUpdate

    clarification: str | None = None

    @model_validator(mode="after")
    def validate_extraction(self):

        absolute_fields = self.update.model_fields_set

        relative_fields = (
            self.relative_update.model_fields_set
        )

        if absolute_fields & relative_fields:
            raise ValueError(
                "A field cannot have both absolute "
                "and relative updates."
            )

        has_changes = bool(
            absolute_fields or relative_fields
        )

        if self.action == "update":

            if not has_changes:
                raise ValueError(
                    "Update action requires changes."
                )

        elif has_changes:
            raise ValueError(
                "Only update actions can contain changes."
            )

        if self.action == "clarify":

            if not self.clarification:
                raise ValueError(
                    "Clarification question is required."
                )

        elif self.clarification is not None:
            raise ValueError(
                "Unexpected clarification."
            )

        return self

class ThreadTravelState(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True
    )

    user_id: str

    thread_id: str

    state: TravelState = Field(
        default_factory=TravelState
    )

    version: int = Field(
        default=0,
        ge=0
    )

    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )

class ThreadStateResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    action: Literal[
        "update",
        "clarify",
        "no_change"
    ]

    record: ThreadTravelState

    changes: dict = Field(
        default_factory=dict
    )

    missing_fields: list[str] = Field(
        default_factory=list
    )

    ready_for_planning: bool

    clarification: str | None = None

class PendingClarification(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True
    )

    user_id: str

    thread_id: str

    field: Literal[
        "budget",
        "duration_days",
        "travellers"
    ]

    operation: Literal[
        "set",
        "increase",
        "decrease"
    ]

    expected_type: Literal["integer"] = "integer"

    question: str = Field(min_length=1)

    state_version: int = Field(ge=0)

    attempts: int = Field(
        default=0,
        ge=0
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )

    expires_at: datetime = Field(
        default_factory=lambda: (
            datetime.now(timezone.utc)
            + timedelta(minutes=10)
        )
    )

    def is_expired(self) -> bool:

        return (
            datetime.now(timezone.utc)
            >= self.expires_at
        )

class ClarificationResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    action: Literal[
        "update",
        "clarify",
        "no_change",
        "cancelled",
        "expired",
        "stale"
    ]

    record: ThreadTravelState

    question: str | None = None

    pending: PendingClarification | None = None

    resolution: Literal[
        "deterministic",
        "llm"
    ]

    changes: dict = Field(
        default_factory=dict
    )

    ready_for_planning: bool = False