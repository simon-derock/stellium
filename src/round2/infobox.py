# Generic infobox reader for every corpus document type (Olympic event, film, officeholder...).
# The box is the leading "[Infobox kind]" block of two-space indented "key: value" lines that
# ends at the first blank line; everything after it is the article body.
from __future__ import annotations

import re
from dataclasses import dataclass

_HEADER = re.compile(r"\[infobox ([^\]]+)\]", re.IGNORECASE)
_FIELD = re.compile(r"^  ([^\s:][^:]*?):(?: (.*))?$")


@dataclass(frozen=True, slots=True)
class Infobox:
    kind: str
    fields: dict[str, str]
    body: str

    def get(self, key: str) -> str | None:
        value = self.fields.get(key, "").strip()
        return value or None


def split_box(text: str) -> tuple[str, str]:
    # Returns (box block, body). A document with no leading box has an empty block.
    stripped = text.lstrip()
    if not _HEADER.match(stripped):
        return "", text
    block, _, body = stripped.partition("\n\n")
    return block, body


def parse_infobox(text: str) -> Infobox | None:
    block, body = split_box(text)
    if not block:
        return None
    lines = block.splitlines()
    header = _HEADER.match(lines[0])
    if header is None:
        return None
    fields: dict[str, str] = {}
    for line in lines[1:]:
        match = _FIELD.match(line)
        # The first value wins: a repeated key later in a box is a rendering artefact.
        if match and match.group(1) not in fields:
            fields[match.group(1)] = (match.group(2) or "").strip()
    return Infobox(kind=header.group(1).strip().casefold(), fields=fields, body=body)
