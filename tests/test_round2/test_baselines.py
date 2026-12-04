# The two baselines of the three-pipeline comparison: what each one reads from TigerGraph, that
# both hand the agent's own composer one prompt, and that their answer lines match the agent's.
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.round2.baselines import Baseline, graphrag, rag
from src.round2.trace import Tracer
from tests.test_round2.fakechat import FakeChat
from tests.test_round2.graphstub import event, medal, stub_tracer

_REPLY = {
    "asked": [{"item": "who won", "established": True}],
    "status": "answered",
    "answer": "Lena Ostrova",
    "citations": ["E1"],
    "explanation": "The event article says so.",
}


def _section(doc_id: str, kind: str, body: str, title: str = "Judo") -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "title": title,
        "kind": kind,
        "position": 0,
        "heading": "",
        "body": body,
        "distance": 0.2,
    }


def _record(doc_id: str, authority: int, finality: str) -> dict[str, Any]:
    return {
        "v_id": doc_id,
        "attributes": {
            "title": f"Record {doc_id}",
            "issuer_kind": "jury",
            "finality": finality,
            "authority": authority,
            "published_local": "2028-07-24 10:00",
            "zone": "PDT",
            "published_utc": "2028-07-24 17:00",
            "data_as_of_utc": "",
            "effective_utc": "",
            "times": [],
            "@via": [],
            "@source": "Athletics jury",
            "body": f"{doc_id} body text.",
        },
    }


def _tracer(chat: FakeChat, **queries: Any) -> Tracer:
    tracer = stub_tracer(queries)
    tracer.chat = chat
    return tracer


def _prompt(chat: FakeChat) -> str:
    return chat.sent[-1][-1]["content"]


def test_rag_is_one_vector_search_and_one_answer_call() -> None:
    chat = FakeChat(_REPLY)
    passages = [_section("E1", "event", "Lena Ostrova won the women's 48 kg final.")]
    tracer = _tracer(chat, similar_sections=lambda params: [{"passages": passages}])
    outcome = rag(tracer, "Who won the women's 48 kg?", "m")
    assert [step.tool for step in tracer.steps] == [
        "embed_query",
        "similar_sections",
        "llm_answer",
        "validate",
    ]
    assert (outcome.status, outcome.answer, outcome.citations) == (
        "answered",
        "Lena Ostrova",
        ("E1",),
    )
    assert "Lena Ostrova won" in _prompt(chat)


def test_graphrag_expands_each_seed_event_to_its_infobox_facts() -> None:
    chat = FakeChat(_REPLY)
    passages = [_section("E1", "event", "The final was held in the evening.")]
    detail = [
        {"events": [event("E1", "Women's 48 kg", 2024, gender="women")]},
        {"medals": [medal("E1", "gold", "KAZ", "Lena Ostrova")]},
        {"results": []},
        {"sections": []},
    ]
    tracer = _tracer(
        chat,
        similar_sections=lambda params: [{"passages": passages}],
        event_detail=lambda params: detail,
    )
    outcome = graphrag(tracer, "Who won the women's 48 kg?", "m")
    tools = [step.tool for step in tracer.steps]
    assert tools == ["embed_query", "similar_sections", "event_detail", "llm_answer", "validate"]
    assert "gold Lena Ostrova (KAZ)" in _prompt(chat)
    assert outcome.status == "answered"


def test_graphrag_follows_a_seed_record_to_every_linked_record() -> None:
    chat = FakeChat(_REPLY | {"citations": ["S2"]})
    passages = [_section("S1", "record", "A blog lists her third.", title="Blog")]
    pack_seen: list[Mapping[str, Any]] = []

    def pack(params: Mapping[str, Any]) -> list[Any]:
        pack_seen.append(params)
        records = [_record("S1", 10, "unverified"), _record("S2", 63, "final_signed")]
        return [
            {"events": []},
            {"medals": []},
            {"results": []},
            {"sections": []},
            {"records": records},
        ]

    tracer = _tracer(
        chat,
        similar_sections=lambda params: [{"passages": passages}],
        evidence_pack=pack,
    )
    graphrag(tracer, "Does the blog supersede the jury?", "m")
    assert pack_seen == [{"event_ids": [], "athlete_ids": [], "record_ids": ["S1"]}]
    prompt = _prompt(chat)
    # The most authoritative record comes first, and the court notes rank them.
    assert prompt.index("Record S2") < prompt.index("Record S1")
    assert "Authority order: S2 (final_signed, 63) > S1 (unverified, 10)" in prompt


def test_baseline_lines_have_the_agents_fields() -> None:
    chat = FakeChat(_REPLY)
    passages = [_section("E1", "event", "Lena Ostrova won.")]
    tracer = _tracer(chat, similar_sections=lambda params: [{"passages": passages}])
    line = Baseline("rag", tracer.tg, chat, "m").answer("q1", "Who won?")
    assert line["tool"] == "rag" and line["status"] == "answered"
    assert line["llm_calls"] == 2  # the query embedding and the answer
    assert line["tigergraph_queries"] == 1
    assert line["input_tokens"] == sum(s.get("input_tokens", 0) for s in line["trace"])
    assert {entry.tag for entry in tracer.tg.log.entries if entry.query == "similar_sections"} == {
        "q1"
    }
