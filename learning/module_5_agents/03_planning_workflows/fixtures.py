from .planning.models import ExecutionPlan, PlanStep


plan = ExecutionPlan(
    goal="Plan a three-day Bengaluru trip",
    steps=[
        PlanStep(
            id=1,
            tool_name="search_flights",
            description="Find flights",
            arguments={
                "origin": "Kolkata",
                "destination": "Bengaluru"
            }
        ),
        PlanStep(
            id=2,
            tool_name="search_hotels",
            description="Find accommodation",
            arguments={
                "destination": "Bengaluru",
                "nights": 2
            }
        ),
        PlanStep(
            id=3,
            tool_name="get_weather",
            description="Check weather",
            arguments={
                "city": "Bengaluru"
            }
        ),
        PlanStep(
            id=4,
            tool_name="get_attractions",
            description="Find attractions",
            arguments={
                "destination": "Bengaluru"
            }
        ),
        PlanStep(
            id=5,
            tool_name="calculate_trip_cost",
            description="Calculate total cost",
            arguments={
                "flight_cost": "$step_1.round_trip_price",
                "hotel_cost": "$step_2.total_price",
                "sightseeing_cost": "$step_4.estimated_cost"
            },
            depends_on=[1, 2, 4]
        )
    ]
)
