# Module 5 agents

Sessions 2 and 3 share the local `agent_core` package. Start at the repository
root with the project virtual environment and dependencies installed.

```sh
source .venv/bin/activate
cd learning/module_5_agents
```

Run both commands below from this directory so Python can resolve
`agent_core` without a path override.

## Session 2 — Agent harness

Set `GROQ_API_KEY` and `GROQ_MODEL` in the environment or the repository
root `.env`. This example calls Groq and may incur charges.

```sh
python -m 02_agent_harness.main
```

## Session 3 — Planning workflows

This placeholder checks the shared runner import and exits offline.

```sh
python -m 03_planning_workflows.main
```

## Offline tests

From the repository root, run the agent tests with a mocked provider.

```sh
python -m unittest tests.test_agent_core
```
