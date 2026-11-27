# Planner prompt and the agent loop with a scripted model and graph.
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.round2.agent import Agent, Settings
from src.round2.plan import TOOLS
from src.round2.planner import Catalog, example_messages, system_prompt
from src.round2.run import log_path_for, read_questions
from tests.test_round2.fakechat import FakeChat
from tests.test_round2.graphstub import event, medal, stub_tracer

_CATALOG = Catalog(("Judo", "Wrestling"), ("2024 Summer",))


def test_prompt_lists_tools_sports_and_games() -> None:
    prompt = system_prompt(_CATALOG)
    assert all(f"- {name}:" in prompt for name in TOOLS)
    assert "Sports: Judo, Wrestling" in prompt and "2024 Summer" in prompt


def test_examples_are_valid_plans_for_known_tools() -> None:
    messages = example_messages()
    plans = [json.loads(m["content"]) for m in messages if m["role"] == "assistant"]
    assert plans and all(plan["tool"] in TOOLS for plan in plans)


def _graph(**more: Any) -> Any:
    events = [event("E1", "Men's 60 kg", 2024, series="judo|60")]
    medals = [medal("E1", "gold", "JPN", "Taro Sato")]
    catalog = [
        {"sports": [{"attributes": {"name": "Judo"}}]},
        {"games": [{"attributes": {"year": 2024, "season": "Summer"}}]},
    ]
    return stub_tracer(
        {
            "catalog": lambda params: catalog,
            "medals": lambda params: [{"events": events}, {"medals": medals}],
            **more,
        }
    ).tg


def _plan(tool: str, **args: Any) -> dict[str, Any]:
    return {"tool": tool, "args": args}


def test_agent_answers_a_structured_question_with_one_llm_call() -> None:
    chat = FakeChat(_plan("nation_medal_leader", sport="Judo", year=2024, season="Summer"))
    agent = Agent(_graph(), chat, Settings("m", "m"))
    line = agent.answer("q1", "Which nation led judo in 2024?")
    assert line["answer"] == {"noc": "JPN", "golds": 1}
    assert (line["status"], line["citations"], line["llm_calls"]) == ("answered", ["E1"], 1)
    tools = [step["tool"] for step in line["trace"]]
    assert tools == ["plan", "medals"]
    assert line["input_tokens"] == sum(s.get("input_tokens", 0) for s in line["trace"])
    assert {entry.tag for entry in agent.tg.log.entries if entry.query == "medals"} == {"q1"}


def test_agent_reports_failures_as_not_in_corpus() -> None:
    chat = FakeChat(_plan("no_such_tool"))
    line = Agent(_graph(), chat, Settings("m", "m")).answer("q2", "?")
    assert (line["status"], line["answer"], line["tool"]) == ("not_in_corpus", None, "error")
    assert "PlanError" in line["explanation"]


def test_a_plan_missing_the_name_its_tool_needs_falls_back_to_text_search() -> None:
    nearest = {
        "doc_id": "E1",
        "title": "Judo",
        "kind": "event",
        "position": 0,
        "heading": "",
        "body": "Taro Sato won the 60 kg title.",
        "distance": 0.3,
    }
    graph = _graph(similar_sections=lambda params: [{"passages": [nearest]}])
    reply = {
        "asked": [{"item": "who won", "established": True}],
        "status": "answered",
        "answer": "Taro Sato",
        "citations": ["E1"],
        "explanation": "The judo article says so.",
    }
    chat = FakeChat(_plan("athlete_medals", colour="gold"), reply)
    line = Agent(graph, chat, Settings("m", "m")).answer("q3", "Who won the judo 60 kg title?")
    tools = [step["tool"] for step in line["trace"]]
    assert tools[:3] == ["plan", "embed_query", "similar_sections"]
    assert any(step["tigergraph"] for step in line["trace"])
    assert (line["status"], line["answer"], line["citations"]) == ("answered", "Taro Sato", ["E1"])


def test_questions_file_and_log_path(tmp_path: Path) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text('{"qid": "a", "question": "Q?", "extra": 1}\n\n', encoding="utf-8")
    assert read_questions(path) == [{"qid": "a", "question": "Q?"}]
    assert log_path_for(tmp_path / "answers_hidden.jsonl") == (
        tmp_path / "logs" / "tigergraph_query_log_hidden.jsonl"
    )
