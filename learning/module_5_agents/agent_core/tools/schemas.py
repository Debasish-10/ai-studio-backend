from typing import Literal
from pydantic import BaseModel, Field, ConfigDict



class ToolArgs(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )


class WeatherArgs(ToolArgs):
    city: str = Field(
        min_length=1,
        description="Name of the city"
    )


class CalculatorArgs(ToolArgs):
    a: float
    b: float

    operation: Literal[
        "add",
        "subtract",
        "multiply",
        "divide"
    ]


class CurrencyArgs(ToolArgs):
    amount: float = Field(ge=0)

    from_currency: str = Field(
        min_length=3,
        max_length=3
    )

    to_currency: str = Field(
        min_length=3,
        max_length=3
    )