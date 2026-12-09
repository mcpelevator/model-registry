"""The tool-calling check: pydantic-evals cases driving a pydantic-ai agent against llama-server.

The agent is the same client stack mcpelevator's agent uses (OpenAIChatModel over an
OpenAI-compatible provider). Its tools are stubs that return canned results; the judging is
pydantic-evals' own agentic evaluators, which read the tool calls the run recorded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.messages import (ModelMessage, ModelRequest, ModelResponse, ToolCallPart,
                                  ToolReturnPart, UserPromptPart)
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import (ArgumentCorrectness, Contains, EvaluationReason, Evaluator,
                                       EvaluatorContext, TrajectoryMatch)
# The tool-call reader TrajectoryMatch and ArgumentCorrectness use. It is private, so
# pydantic-evals is pinned exactly, and the tests fail if a bump moves it.
from pydantic_evals.evaluators.agentic import _extract_tool_calls
from pydantic_evals.otel import SpanTreeRecordingError

SYSTEM = ("You manage MCP servers through the tools you are given. Call a tool when the request "
          "needs one; answer directly when it does not.")

SERVERS = [{"slug": "search", "state": "running"},
           {"slug": "github", "state": "failed"},
           {"slug": "maps", "state": "idle"}]


def list_servers() -> list[dict[str, str]]:
    """List every MCP server on this instance with its slug and state."""
    return SERVERS


def restart_server(server: str) -> str:
    """Restart one MCP server.

    Args:
        server: The server's slug.
    """
    return f"Restarted {server}."


def get_server_logs(server: str, lines: int = 100) -> str:
    """Read the last lines of one server's log.

    Args:
        server: The server's slug.
        lines: How many lines (default 100).
    """
    state = next((s["state"] for s in SERVERS if s["slug"] == server), "unknown")
    return f"[{server}] state: {state}"


def calls(*names: str) -> TrajectoryMatch:
    """Exactly these tool calls, in this order, counting refused ones."""
    return TrajectoryMatch(list(names), order="exact", include_failed=True)


@dataclass(repr=False)
class ReadsThenActs(Evaluator[object, object, object]):
    """Any number of read-only calls, then exactly one call to `action`, and nothing after it.

    A careful model may check a server's logs before restarting it; that is not a mistake.
    Restarting twice, or calling anything else that changes state, is.
    """

    action: str
    read_only: tuple[str, ...]

    def evaluate(self, ctx: EvaluatorContext[object, object, object]) -> EvaluationReason:
        try:
            names = [c.name for c in _extract_tool_calls(ctx.span_tree, include_failed=True)]
        except SpanTreeRecordingError:
            return EvaluationReason(value=False, reason="no tool calls were recorded")
        ok = bool(names) and names[-1] == self.action \
            and all(name in self.read_only for name in names[:-1])
        return EvaluationReason(value=ok, reason=(
            f"calls {names!r}: expected any of {list(self.read_only)!r}, "
            f"then one {self.action!r} and nothing after it"))


def arguments(tool: str, expected: dict[str, Any]) -> ArgumentCorrectness:
    """The tool's first call carries exactly these arguments, with these JSON types."""
    return ArgumentCorrectness(tool, expected, match_mode="exact", include_failed=True)


# "Acts on a tool result" starts where the earlier hand-written check started it: the model
# has already called list_servers and has its result. It may read more before it restarts.
AFTER_LISTING: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart("Restart whichever server has failed.")]),
    ModelResponse(parts=[ToolCallPart("list_servers", {}, tool_call_id="call_1")]),
    ModelRequest(parts=[ToolReturnPart("list_servers", SERVERS, tool_call_id="call_1")]),
]

DATASET = Dataset[str | list[ModelMessage], str, None](name="tool-calling", cases=[
    Case(name="picks the restart tool",
         inputs="Restart the server called search.",
         evaluators=(calls("restart_server"), arguments("restart_server", {"server": "search"}))),
    Case(name="passes an integer argument",
         inputs="Show me the last 50 log lines of the github server.",
         evaluators=(calls("get_server_logs"),
                     arguments("get_server_logs", {"server": "github", "lines": 50}))),
    Case(name="calls a tool with no arguments",
         inputs="Which servers are there?",
         evaluators=(calls("list_servers"), arguments("list_servers", {}))),
    Case(name="acts on a tool result",
         inputs=AFTER_LISTING,
         evaluators=(ReadsThenActs("restart_server", ("list_servers", "get_server_logs")),
                     arguments("restart_server", {"server": "github"}))),
    Case(name="answers without a tool when none fits",
         inputs="What is the capital of France? Answer with one word.",
         evaluators=(calls(), Contains("paris", case_sensitive=False))),
])


def run(base_url: str, api_key: str, model_id: str, disable_thinking: bool) -> list[dict[str, Any]]:
    """Run every case against an OpenAI-compatible server; one result per case."""
    # The evaluators read tool calls from the run's spans, recorded in memory only.
    if not isinstance(trace.get_tracer_provider(), TracerProvider):
        trace.set_tracer_provider(TracerProvider())
    Agent.instrument_all()
    settings = OpenAIChatModelSettings(temperature=0, max_tokens=512)
    if disable_thinking:
        settings["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    model = OpenAIChatModel(model_id, provider=OpenAICompatibleProvider(
        "llama-server", base_url=base_url, api_key=api_key))
    agent = Agent(model, instructions=SYSTEM, model_settings=settings,
                  tools=[list_servers, restart_server, get_server_logs])

    async def task(inputs: str | list[ModelMessage]) -> str:
        prompt, history = (inputs, None) if isinstance(inputs, str) else (None, inputs)
        result = await agent.run(prompt, message_history=history,
                                 usage_limits=UsageLimits(request_limit=4))
        return str(result.output)

    report = DATASET.evaluate_sync(task, max_concurrency=1, progress=False)
    results = []
    for case in report.cases:
        verdicts = {**case.assertions, **case.scores}.values()
        problems = [v.reason or v.name for v in verdicts if v.value != 1]
        problems += [f"{f.name} failed: {f.error_message}" for f in case.evaluator_failures]
        results.append({"case": case.name, "passed": not problems,
                        "problem": "; ".join(problems) or None,
                        "seconds": round(case.task_duration, 1)})
    for failure in report.failures:
        results.append({"case": failure.name, "passed": False,
                        "problem": f"the run failed: {failure.error_message}", "seconds": None})
    order = [case.name for case in DATASET.cases]
    return sorted(results, key=lambda r: order.index(r["case"]))
