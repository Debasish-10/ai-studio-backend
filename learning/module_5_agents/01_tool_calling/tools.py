def get_weather(city: str) -> dict:
    weather_data = {
        "kolkata": {
            "temperature": 25,
            "condition": "Sunny"
        },
        "bengaluru": {
            "temperature": 22,
            "condition": "Cloudy"
        }
    }

    return {
        "city": city,
        **weather_data.get(
            city.lower(),
            {"error": "Weather data unavailable"}
        )
    }

def calculator(a: float, b: float, operation: str):
    if operation == "add":
        return a + b
    elif operation == "subtract":
        return a - b
    elif operation == "multiply":
        return a * b
    elif operation == "divide":
        if b == 0:
            return {"error": "Division by zero"}
        return a / b

    return {"error": "Unsupported operation"}


def convert_currency(amount: float, from_currency: str, to_currency: str):
    rates = {
        ("USD", "INR"): 85.0,
        ("INR", "USD"): 1 / 85.0,
        ("EUR", "INR"): 92.0
    }

    rate = rates.get((from_currency.upper(), to_currency.upper()))

    if rate is None:
        return {"error": "Unsupported currency pair"}

    return {
        "amount": amount,
        "converted_amount": round(amount * rate, 2),
        "currency": to_currency
    }


TOOL_REGISTRY = {
    "get_weather": get_weather,
    "calculator": calculator,
    "convert_currency": convert_currency
}