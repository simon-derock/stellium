# Section splitter for article bodies (Wikipedia articles and LA 2028 event articles).
from __future__ import annotations

from src.round2.sections import Section, section_text, split_sections

_BODY = (
    "The women's triple jump took place on 29-30 July.\n\n"
    "Elin Bergkvist of FIN won the gold medal.\n\n"
    "Medal reallocation\n"
    "Kateryna Novakovic originally finished first, but was disqualified.\n\n"
    "Results table\n"
    "Rank | Athlete | Nation | Mark\n"
    "1 | Elin Bergkvist | FIN | 14.92 m"
)


def test_lead_paragraphs_form_an_untitled_section() -> None:
    sections = split_sections(_BODY)
    assert sections[0] == Section(
        "",
        "The women's triple jump took place on 29-30 July.\n\n"
        "Elin Bergkvist of FIN won the gold medal.",
    )
    assert [section.heading for section in sections] == ["", "Medal reallocation", "Results table"]


def test_section_text_is_case_insensitive() -> None:
    sections = split_sections(_BODY)
    assert section_text(sections, "medal REALLOCATION") == (
        "Kateryna Novakovic originally finished first, but was disqualified."
    )
    assert section_text(sections, "Conditions") is None


def test_sentence_paragraphs_are_not_headings() -> None:
    body = "Short sentence.\nmore text\n\nlower case start\nmore"
    sections = split_sections(body)
    assert [section.heading for section in sections] == [""]
    assert sections[0].text == body


def test_untitled_paragraphs_continue_the_current_section() -> None:
    body = "Summary\nFirst part.\n\nSecond part without heading."
    assert split_sections(body) == [
        Section("Summary", "First part.\n\nSecond part without heading.")
    ]
