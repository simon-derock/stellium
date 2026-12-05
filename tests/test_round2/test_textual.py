# Composer and validator: grounding, citations, status from the asked list, evidence handling.
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from src.round2.plan import Args
from src.round2.textual import (
    Evidence,
    as_of_limit,
    compose,
    court_notes,
    distinct,
    ground,
    rank,
    search_text,
    share_budget,
    source_records,
    status_from_slots,
    within_budget,
)
from src.round2.trace import Tracer
from tests.test_round2.fakechat import FakeChat
from tests.test_round2.graphstub import event, stub_tracer

_EVIDENCE = [
    Evidence("D1", "Cocoon – Production", "Cocoon was edited by Daniel Hanley for Ron Howard."),
    Evidence("D2", "Splash – Plot", "A mermaid story released in 1984."),
]


def _tracer(chat: FakeChat, queries: Mapping[str, Any] | None = None) -> Tracer:
    base = stub_tracer(queries or {})
    return Tracer(base.tg, chat)


def _reply(answer: str | None, cites: list[str], *established: bool) -> dict[str, Any]:
    return {
        "asked": [{"item": f"item {i}", "established": flag} for i, flag in enumerate(established)],
        "status": "answered",
        "answer": answer,
        "citations": cites,
        "explanation": "because",
    }


def test_status_follows_the_asked_list_not_the_label() -> None:
    assert status_from_slots(_reply("x", [], True, True)) == "answered"
    assert status_from_slots(_reply("x", [], True, False)) == "partial"
    assert status_from_slots(_reply("x", [], False)) == "not_in_corpus"
    assert status_from_slots({"status": "partial"}) == "partial"
    assert status_from_slots({"status": "maybe"}) == "not_in_corpus"


def test_grounding_rejects_numbers_found_nowhere() -> None:
    assert ground("It grossed $76.1 million.", _EVIDENCE) == (False, ["76.1"])
    assert ground("Released in 1984.", _EVIDENCE) == (True, [])
    assert ground("He missed 1984.", [], planned="men's foil 1984") == (True, [])
    assert ground("No numbers here.", _EVIDENCE) == (True, [])


def test_compose_keeps_only_evidence_citations() -> None:
    chat = FakeChat(_reply("Ron Howard directed it.", ["D1", "D9"], True))
    outcome = compose(
        _tracer(chat), "Who directed Cocoon?", _EVIDENCE, model="m", sources=False, gathered="G."
    )
    assert (outcome.status, outcome.answer, outcome.citations) == (
        "answered",
        "Ron Howard directed it.",
        ("D1",),
    )
    assert outcome.explanation.startswith("G.")


def test_compose_turns_an_invented_figure_into_not_in_corpus() -> None:
    chat = FakeChat(_reply("Cocoon grossed $85 million.", ["D1"], True))
    tracer = _tracer(chat)
    outcome = compose(
        tracer, "What did Cocoon gross?", _EVIDENCE, model="m", sources=False, gathered=""
    )
    assert (outcome.status, outcome.answer) == ("not_in_corpus", None)
    assert "rejected: 85" in outcome.explanation
    assert tracer.steps[-1].tool == "validate" and "rejected" in str(tracer.steps[-1].note)


def test_compose_cites_by_overlap_when_the_model_cites_nothing() -> None:
    chat = FakeChat(_reply("Daniel Hanley edited Cocoon.", [], True))
    outcome = compose(
        _tracer(chat), "Who edited Cocoon?", _EVIDENCE, model="m", sources=False, gathered=""
    )
    assert outcome.citations == ("D1",)


def test_no_evidence_means_no_llm_call() -> None:
    chat = FakeChat()
    outcome = compose(_tracer(chat), "q", [], model="m", sources=False, gathered="")
    assert outcome.status == "not_in_corpus" and not chat.sent


def test_source_rules_are_added_only_for_records() -> None:
    chat = FakeChat(_reply("x", [], True), _reply("x", [], True))
    tracer = _tracer(chat)
    compose(tracer, "q", _EVIDENCE[:1], model="m", sources=True, gathered="")
    compose(tracer, "q", _EVIDENCE[:1], model="m", sources=False, gathered="")
    assert "most authoritative" in chat.sent[0][0]["content"]
    assert "most authoritative" not in chat.sent[1][0]["content"]


def test_rank_and_budget() -> None:
    ranked = rank(_EVIDENCE, ["mermaid"], keep=2)
    assert ranked[0].doc_id == "D2"
    big = [Evidence(str(i), "label", "x" * 3000) for i in range(5)]
    assert len(within_budget(big, limit=7000)) == 2
    assert len(within_budget(big[:1], limit=10)) == 1


def test_as_of_limits() -> None:
    assert as_of_limit("2028-07-02") == "2028-07-02 23:59"
    assert as_of_limit("2028-07-02T09:30") == "2028-07-02 09:30"
    assert as_of_limit("early July") is None and as_of_limit(None) is None


def _record(doc_id: str, title: str, published: str, authority: int) -> dict[str, Any]:
    return {
        "v_id": doc_id,
        "attributes": {
            "title": title,
            "published_local": published,
            "zone": "PDT",
            "published_utc": published,
            "issuer_kind": "games_official",
            "finality": "final_signed",
            "authority": authority,
            "data_as_of_utc": "",
            "effective_utc": "",
            "times": ["18:30 PDT = 2028-07-16 01:30 UTC"],
            "body": f"{title} body.",
            "@via": ["about"],
            "@source": "Jury",
        },
    }


def _pack(records: list[dict[str, Any]]) -> Callable[[Mapping[str, Any]], list[Any]]:
    def respond(params: Mapping[str, Any]) -> list[Any]:
        return [
            {"events": [event("E1", "Men's 100 metres", 2028, sport="Athletics")]},
            {"medals": []},
            {"results": []},
            {"sections": []},
            {"records": records},
        ]

    return respond


def test_source_records_orders_by_authority_and_applies_as_of() -> None:
    records = [
        _record("S1", "Blog repost", "2028-07-24 11:40", 0),
        _record("S2", "Jury result", "2028-07-23 22:15", 63),
        _record("S3", "Scoreboard", "2028-07-23 21:09", 22),
    ]
    events = [event("E1", "Men's 100 metres", 2028, sport="Athletics")]
    chat = FakeChat(_reply("Jury result stands.", ["S2"], True))
    tracer = _tracer(
        chat,
        {"events": lambda params: [{"events": events}], "evidence_pack": _pack(records)},
    )
    args = Args(sport="Athletics", year=2028, event="men's 100 metres", as_of="2028-07-23")
    outcome = source_records(tracer, args, "Who was third as of 23 July?", "m")
    sent = chat.sent[0][1]["content"]
    assert sent.index("[S2]") < sent.index("[S3]") and "[S1]" not in sent
    assert "times stated: 18:30 PDT = 2028-07-16 01:30 UTC" in sent
    assert "1 published after 2028-07-23 left out" in outcome.explanation


def test_a_cut_off_before_every_record_is_ignored() -> None:
    records = [_record("S2", "Jury result", "2028-07-23 22:15", 63)]
    events = [event("E1", "Men's 100 metres", 2028, sport="Athletics")]
    chat = FakeChat(_reply("Jury result stands.", ["S2"], True))
    tracer = _tracer(
        chat,
        {"events": lambda params: [{"events": events}], "evidence_pack": _pack(records)},
    )
    args = Args(sport="Athletics", year=2028, event="men's 100 metres", as_of="2024-07-24")
    outcome = source_records(tracer, args, "q", "m")
    assert "[S2]" in chat.sent[0][1]["content"]
    assert "was not applied" in outcome.explanation


def test_text_hits_on_records_hop_to_their_evidence_pack() -> None:
    passages = [
        {
            "doc_id": "S9",
            "title": "Newsletter",
            "kind": "record",
            "position": 0,
            "heading": "",
            "body": "42 competitors",
        }
    ]
    seen: list[Mapping[str, Any]] = []

    def pack(params: Mapping[str, Any]) -> list[Any]:
        seen.append(params)
        return _pack([_record("S9", "Newsletter", "2028-07-28 09:00", 20)])(params)

    chat = FakeChat(_reply("The newsletter confused slots.", ["S9"], True))
    tracer = _tracer(
        chat,
        {
            "bm25_sections": lambda params: [{"matches": 1}, {"passages": passages}],
            "evidence_pack": pack,
        },
    )
    outcome = search_text(tracer, Args(mention="newsletter"), "Why 42?", "m")
    assert seen[0]["record_ids"] == ["S9"]
    assert outcome.citations == ("S9",)


def _note_record(
    doc_id: str, authority: int, published: str, *, as_of: str = "", times: tuple[str, ...] = ()
) -> dict[str, Any]:
    record = _record(doc_id, doc_id, published, authority)
    record["attributes"] |= {
        "published_utc": published,
        "data_as_of_utc": as_of,
        "times": list(times),
        "finality": "f",
    }
    return record


def test_court_notes_rank_and_find_same_moments_and_copies() -> None:
    records = [
        _note_record("S11", 22, "2028-07-24 04:09", as_of="2028-07-24 04:07"),
        _note_record("S31", 63, "2028-07-24 05:15"),
        _note_record("S16", 0, "2028-07-24 18:40", as_of="2028-07-24 04:07"),
        _note_record("S26", 42, "2028-07-15 23:00", times=("18:30 PDT = 2028-07-16 01:30 UTC",)),
        _note_record(
            "S15",
            21,
            "2028-07-15 23:10",
            times=("01:30 UTC = 2028-07-16 01:30 UTC", "15 July = 2028-07-15 00:00 UTC"),
        ),
    ]
    notes = court_notes(records).splitlines()
    assert notes[0].startswith("Authority order: S31 (f, 63) > S26 (f, 42) > S11")
    assert "Same moment 2028-07-16 01:30 UTC is stated by S15, S26." in notes
    assert "S16 carries data as of 2028-07-24 04:07 UTC, the data S11 published first." in notes
    assert not any("00:00" in line for line in notes)
    assert court_notes([]) == ""


def test_notices_and_duplicate_tables_are_left_out_of_evidence() -> None:
    from src.round2.textual import _section_evidence
    from src.round2.tools import event_rows

    events = {row.event_id: row for row in event_rows([event("E1", "Men's sabre", 2028)])}
    sections = [
        {
            "doc_id": "E1",
            "position": 0,
            "heading": "",
            "body": "[Synthetic document: fictional.]  The sabre was held.",
        },
        {"doc_id": "E1", "position": 1, "heading": "Results table", "body": "Rank | Athlete"},
    ]
    evidence = _section_evidence(events, sections)
    assert [item.text for item in evidence] == ["The sabre was held."]


def test_reciprocal_rank_fusion_rewards_agreement() -> None:
    from src.round2.textual import fuse

    a, b, c = (Evidence(doc, doc, "text") for doc in ("A", "B", "C"))
    assert fuse([a, b], [b, c]) == [b, a, c]
    assert fuse([], [c]) == [c]
    assert fuse() == []


def _passage(doc: str, body: str, distance: float | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "doc_id": doc,
        "title": doc,
        "kind": "film",
        "position": 0,
        "heading": "",
        "body": body,
    }
    if distance is not None:
        row["distance"] = distance
    return row


def test_search_text_fuses_literal_hits_with_nearest_sections() -> None:
    literal = [_passage("D9", "A rock band toured in 1973.")]
    nearest = [
        _passage("D1", "Crowe wrote for Rolling Stone magazine from 1973.", 0.31),
        _passage("D7", "Far away and unrelated.", 0.92),
    ]
    queries = {
        "bm25_sections": lambda params: [{"matches": 1}, {"passages": literal}],
        "similar_sections": lambda params: [{"passages": nearest}],
        "film_detail": lambda params: [{"films": []}, {"directed": []}],
    }
    chat = FakeChat(_reply("Cameron Crowe", ["D1"], True))
    tracer = _tracer(chat, queries)
    outcome = search_text(
        tracer, Args(mention="rock music magazine"), "Who wrote for a rock magazine?", "m"
    )
    assert (outcome.answer, outcome.citations) == ("Cameron Crowe", ("D1",))
    sent = chat.sent[0][-1]["content"]
    assert "[D1]" in sent and "[D9]" in sent and "[D7]" not in sent
    assert chat.embedded == ["Who wrote for a rock magazine?"]
    tools = [step.tool for step in tracer.steps]
    assert tools == [
        "bm25_sections",
        "embed_query",
        "similar_sections",
        "film_detail",
        "llm_answer",
        "validate",
    ]
    embed = next(step for step in tracer.steps if step.tool == "embed_query")
    assert embed.input_tokens == 10 and embed.output_tokens == 0


def test_search_text_with_nothing_near_says_so_without_composing() -> None:
    queries = {
        "bm25_sections": lambda params: [{"matches": 0}, {"passages": []}],
        "similar_sections": lambda params: [{"passages": [_passage("D7", "Unrelated.", 0.95)]}],
    }
    chat = FakeChat()
    outcome = search_text(_tracer(chat, queries), Args(mention="Mars chef"), "Robot chef?", "m")
    assert outcome.status == "not_in_corpus" and chat.sent == []


def test_one_long_passage_cannot_push_the_others_out() -> None:
    long = Evidence("D1", "Jurassic Park – Plot", "An employee " + "x " * 5000, "film")
    short = [Evidence(f"D{i}", f"Film {i}", f"Short passage {i}.", "film") for i in range(2, 6)]
    kept = share_budget([long, *short], ["employee"], 2_000)
    assert [item.doc_id for item in kept] == ["D1", "D2", "D3", "D4", "D5"]
    assert sum(len(item.render()) for item in kept) <= 2_100
    assert "employee" in kept[0].text and kept[1].text == "Short passage 2."


def test_search_text_reads_credits_of_films_it_lands_on() -> None:
    nearest = [_passage("F1", "A weatherman relives one day in Punxsutawney.", 0.5)]
    nearest[0]["kind"] = "film"
    film = {"v_id": "F1", "attributes": {"title": "Groundhog Day", "credits": "Music by: Fenton."}}
    queries = {
        "bm25_sections": lambda params: [{"matches": 0}, {"passages": []}],
        "similar_sections": lambda params: [{"passages": nearest}],
        "film_detail": lambda params: [{"films": [film]}, {"directed": []}],
    }
    chat = FakeChat(_reply("George Fenton", ["F1"], True))
    tracer = _tracer(chat, queries)
    outcome = search_text(
        tracer, Args(mention="weatherman"), "Who scored the weatherman film?", "m"
    )
    assert outcome.answer == "George Fenton"
    assert "Groundhog Day | infobox credits\nMusic by: Fenton." in chat.sent[0][-1]["content"]
    assert "film_detail" in [step.tool for step in tracer.steps]


def test_search_text_queries_the_word_index_with_folded_words() -> None:
    seen: list[Mapping[str, Any]] = []

    def bm25(params: Mapping[str, Any]) -> list[Any]:
        seen.append(params)
        return [{"matches": 0}, {"passages": []}]

    queries = {
        "bm25_sections": bm25,
        "similar_sections": lambda params: [{"passages": []}],
    }
    search_text(_tracer(FakeChat(), queries), Args(mention="Áron Szilágyi"), "Who?", "m")
    assert seen[0]["words"] == ["aron", "szilagyi"]


def test_distinct_keeps_one_copy_of_each_section_and_text() -> None:
    first = Evidence("D1", "A | Final", "Same paragraph.", "event", "D1#s2")
    again = Evidence("D1", "Event A | Final", "Other text.", "event", "D1#s2")
    copy = Evidence("D2", "B | Final", "Same paragraph.", "event", "D2#s2")
    other = Evidence("D3", "C | Final", "Different.", "event", "D3#s1")
    assert distinct([first, again, copy, other]) == [first, other]


def _neighbour(side: str) -> Callable[[Mapping[str, Any]], list[Any]]:
    def reply(params: Mapping[str, Any]) -> list[Any]:
        assert params == {"section_ids": ["D1#s3"], "side": side}
        row = {
            "from_id": "D1#s3",
            "doc_id": "D1",
            "title": "Cocoon",
            "kind": "film",
            "position": 4,
            "heading": "Release",
            "body": "It opened on 21 June 1985.",
        }
        return [{"neighbors": [row]}]

    return reply


def test_compose_reads_the_next_section_once_when_asked() -> None:
    passage = Evidence("D1", "Cocoon | Production", "Filming ended in May.", "film", "D1#s3")
    first = {**_reply(None, [], False), "read": [{"passage": 1, "side": "next"}]}
    chat = FakeChat(first, _reply("21 June 1985", ["D1"], True))
    tracer = _tracer(chat, {"neighbor_sections": _neighbour("next")})
    outcome = compose(tracer, "When did it open?", [passage], model="m", sources=False, gathered="")
    assert (outcome.answer, outcome.citations) == ("21 June 1985", ("D1",))
    assert "- read:" in chat.sent[0][0]["content"] and "- read:" not in chat.sent[1][0]["content"]
    second = chat.sent[1][-1]["content"]
    assert second.index("(1) [D1] Cocoon | Production") < second.index("(2) [D1] Cocoon | Release")
    tools = [step.tool for step in tracer.steps]
    assert tools == ["llm_answer", "read_next", "llm_answer", "validate"]


def test_compose_without_sections_or_reads_offers_no_read() -> None:
    chat = FakeChat(_reply("Daniel Hanley", ["D1"], True), _reply("Daniel Hanley", ["D1"], True))
    compose(_tracer(chat), "Editor?", _EVIDENCE, model="m", sources=False, gathered="")
    passage = Evidence("D1", "Cocoon | Production", "Edited by Daniel Hanley.", "film", "D1#s3")
    compose(_tracer(chat), "Editor?", [passage], model="m", sources=False, gathered="", reads=False)
    assert all("- read:" not in sent[0]["content"] for sent in chat.sent)
