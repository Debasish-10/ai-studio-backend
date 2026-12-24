from .fixtures import plan

from .planning.fingerprint import PlanFingerprinter
from .planning.plan_history import PlanHistory


fingerprinter = PlanFingerprinter()

history = PlanHistory()


initial_plan = plan.model_copy(deep=True)

initial_plan.constraints.budget = 15000

for step in initial_plan.steps:

    if step.tool_name == "search_budget_hotels":
        step.tool_name = "search_hotels"


def compare_plans(original, candidate):

    history = PlanHistory()

    history.register(original)

    original_fp = fingerprinter.generate(original)

    candidate_fp = fingerprinter.generate(candidate)

    print("\nOriginal:", original_fp)
    print("Candidate:", candidate_fp)

    print("Same fingerprint:", original_fp == candidate_fp)

    print("Duplicate:", history.contains(candidate))

    print("Registered:", history.register(candidate))

    print("Unique plans:", history.total_unique_plans)


#     print("\n========== EXPERIMENT 1 ==========")

# candidate = initial_plan.model_copy(deep=True)

# compare_plans(initial_plan, candidate)

# print("\n========== EXPERIMENT 2 ==========")

# candidate = initial_plan.model_copy(deep=True)

# candidate.steps[0].description = (
#     "Search for the most suitable flight options."
# )

# compare_plans(initial_plan, candidate)

# print("\n========== EXPERIMENT 3 ==========")

# candidate = initial_plan.model_copy(deep=True)

# candidate.steps.reverse()

# compare_plans(initial_plan, candidate)

# print("\n========== EXPERIMENT 4 ==========")

# candidate = initial_plan.model_copy(deep=True)

# for step in candidate.steps:

#     if step.tool_name == "calculate_trip_cost":

#         step.depends_on = [4, 2, 1]

# compare_plans(initial_plan, candidate)

# print("\n========== EXPERIMENT 5 ==========")

# candidate = initial_plan.model_copy(deep=True)

# for step in candidate.steps:

#     if step.tool_name == "search_hotels":

#         step.tool_name = "search_budget_hotels"

# compare_plans(initial_plan, candidate)

# print("\n========== EXPERIMENT 6 ==========")

# candidate = initial_plan.model_copy(deep=True)

# for step in candidate.steps:

#     if step.tool_name == "search_hotels":

#         step.arguments["nights"] = 4

# compare_plans(initial_plan, candidate)

# print("\n========== EXPERIMENT 7 ==========")

# candidate = initial_plan.model_copy(deep=True)

# candidate.constraints.budget = 20000

# compare_plans(initial_plan, candidate)

print("\n========== EXPERIMENT 8 ==========")

history = PlanHistory()

plan_a = initial_plan.model_copy(deep=True)

plan_b = initial_plan.model_copy(deep=True)

for step in plan_b.steps:

    if step.tool_name == "search_hotels":

        step.tool_name = "search_budget_hotels"


plans = [
    plan_a,
    plan_b,
    plan_a,
    plan_b,
]

for iteration, candidate in enumerate(plans, start=1):

    print(f"\nIteration: {iteration}")

    fingerprint = fingerprinter.generate(candidate)

    print("Fingerprint:", fingerprint[:12])

    if not history.register(candidate):

        print("STOP: Previously attempted plan detected.")

        break

    print("Plan accepted.")

print("\nUnique plans:", history.total_unique_plans)