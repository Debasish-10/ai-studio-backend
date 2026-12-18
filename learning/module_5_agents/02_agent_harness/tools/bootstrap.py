from tools.registry import ToolRegistry, ToolDefinition

from tools.functions import (
    get_weather,
    calculator,
    convert_currency
)

from tools.schemas import (
    WeatherArgs,
    CalculatorArgs,
    CurrencyArgs
)


def initialize_tools() -> ToolRegistry:

    registry = ToolRegistry()

    registry.register(
        ToolDefinition(
            name="get_weather",
            description="Get mock weather information",
            function=get_weather,
            args_model=WeatherArgs
        )
    )

    registry.register(
        ToolDefinition(
            name="calculator",
            description="Perform mathematical calculations",
            function=calculator,
            args_model=CalculatorArgs
        )
    )

    registry.register(
        ToolDefinition(
            name="convert_currency",
            description="Convert currencies using mock rates",
            function=convert_currency,
            args_model=CurrencyArgs
        )
    )

    return registry