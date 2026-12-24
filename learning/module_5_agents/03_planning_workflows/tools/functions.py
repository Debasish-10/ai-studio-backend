def search_flights(
    origin: str,
    destination: str
) -> dict:

    return {
        "airline": "Mock Airlines",
        "origin": origin,
        "destination": destination,
        "round_trip_price": 10000
    }


def search_hotels(
    destination: str,
    nights: int
) -> dict:

    price_per_night = 2500

    return {
        "hotel": "Mock Grand Hotel",
        "destination": destination,
        "price_per_night": price_per_night,
        "nights": nights,
        "total_price": price_per_night * nights
    }


def get_attractions(
    destination: str
) -> dict:

    return {
        "destination": destination,
        "places": [
            "Lalbagh Botanical Garden",
            "Bangalore Palace",
            "Cubbon Park"
        ],
        "estimated_cost": 2000
    }


def calculate_trip_cost(
    flight_cost: int,
    hotel_cost: int,
    sightseeing_cost: int
) -> dict:

    return {
        "total_cost": (
            flight_cost
            + hotel_cost
            + sightseeing_cost
        )
    }

def search_budget_hotels(
    destination: str,
    nights: int
) -> dict:

    price_per_night = 1200

    return {
        "hotel": "Mock Budget Inn",
        "destination": destination,
        "price_per_night": price_per_night,
        "nights": nights,
        "total_price": price_per_night * nights
    }