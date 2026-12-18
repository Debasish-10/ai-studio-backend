import json
from unittest import TestCase
from unittest.mock import Mock

from learning.module_5_agents.agent_core.agent.runner import AgentRunner
from learning.module_5_agents.agent_core.config import AgentConfig
from learning.module_5_agents.agent_core.providers.base import LLMProvider
from learning.module_5_agents.agent_core.providers.models import LLMResponse, TokenUsage, ToolCall
from learning.module_5_agents.agent_core.providers.pricing import ModelPricing
from learning.module_5_agents.agent_core.tools.bootstrap import initialize_tools
from learning.module_5_agents.agent_core.tools.executor import ToolExecutor


class AgentCoreTests(TestCase):
    def setUp(self):
        self.provider = Mock(spec=LLMProvider)
        self.usage = TokenUsage(prompt_tokens=10, completion_tokens=2, total_tokens=12)
        self.request = LLMResponse(
            finish_reason="tool_calls",
            usage=self.usage,
            tool_calls=[
                ToolCall(id="1", name="calculator", arguments='{"a":2,"b":3,"operation":"add"}'),
                ToolCall(id="2", name="calculator", arguments='{}'),
                ToolCall(id="3", name="get_weather", arguments='{"city":"Kolkata"}'),
            ],
        )

    def runner(self, **limits):
        registry = initialize_tools()
        config = AgentConfig(
            name="Test", system_prompt="Use tools", allowed_tools={"calculator"}, **limits
        )
        return AgentRunner(
            self.provider, registry, ToolExecutor(registry), config,
            ModelPricing(input_per_million=0.5, output_per_million=1),
        )

    def test_tool_round(self):
        self.provider.invoke.side_effect = [
            self.request,
            LLMResponse(content="5", finish_reason="stop", usage=self.usage),
        ]
        result = self.runner(max_total_tokens=40).run("Add 2 and 3")
        self.assertEqual((result.status, result.content, result.total_tokens), ("completed", "5", 24))
        self.assertEqual((result.llm_calls, result.tool_rounds, result.tool_calls), (2, 1, 3))
        self.assertAlmostEqual(result.estimated_cost_usd, 0.000014, places=12)
        self.assertTrue(result.cost_complete)
        request = self.provider.invoke.call_args.kwargs
        self.assertEqual(request["max_completion_tokens"], 28)
        self.assertEqual([t["function"]["name"] for t in request["tools"]], ["calculator"])
        outputs = [json.loads(m["content"]) for m in request["messages"] if m["role"] == "tool"]
        self.assertEqual(outputs[0]["data"], 5)
        self.assertEqual(outputs[1]["error_code"], "VALIDATION_ERROR")
        self.assertEqual(outputs[2]["error_code"], "TOOL_ACCESS_DENIED")

    def test_budgets_stop_before_tool_execution(self):
        for limits, error in [
            ({"max_total_tokens": 12}, "Maximum token budget reached"),
            ({"max_cost_usd": 0.000006}, "Maximum cost budget reached"),
            ({"max_tool_rounds": 0}, "Maximum tool rounds reached"),
            ({"max_tool_calls": 2}, "Maximum tool calls reached"),
        ]:
            with self.subTest(limits=limits):
                self.provider.invoke.side_effect = [self.request]
                result = self.runner(**limits).run("Use tools")
                self.assertEqual(result.status, "limit_reached")
                self.assertEqual(result.error, error)
                self.assertEqual(result.tool_calls, 0)
                self.assertAlmostEqual(result.estimated_cost_usd, 0.000007, places=12)
                self.assertTrue(result.cost_complete)

    def test_cost_for_truncated_and_failed_responses(self):
        for reason, status in [("length", "incomplete"), ("unexpected", "failed")]:
            with self.subTest(reason=reason):
                self.provider.invoke.return_value = LLMResponse(
                    finish_reason=reason, usage=self.usage
                )
                result = self.runner().run("Answer")
                self.assertEqual(result.status, status)
                self.assertAlmostEqual(result.estimated_cost_usd, 0.000007, places=12)
                self.assertTrue(result.cost_complete)

    def test_missing_usage_preserves_partial_cost(self):
        self.provider.invoke.side_effect = [
            self.request,
            LLMResponse(content="5", finish_reason="stop"),
        ]
        result = self.runner().run("Add 2 and 3")
        self.assertEqual(result.status, "completed")
        self.assertAlmostEqual(result.estimated_cost_usd, 0.000007, places=12)
        self.assertFalse(result.cost_complete)

    def test_missing_pricing_marks_cost_incomplete(self):
        runner = self.runner()
        runner.pricing = None
        self.provider.invoke.return_value = LLMResponse(finish_reason="stop", usage=self.usage)
        result = runner.run("Answer")
        self.assertTrue(result.usage_complete)
        self.assertEqual(result.estimated_cost_usd, 0.0)
        self.assertFalse(result.cost_complete)
