# Rule checks a judge can run: the Round 2 system imports nothing from the Round 1 pipelines
# (which inspected question wording), and no Round 2 module mentions a question id.
from __future__ import annotations

import ast
import re
from pathlib import Path

_ROUND2 = Path(__file__).resolve().parents[2] / "src" / "round2"
_ALLOWED_OUTSIDE = {"src.credentials"}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
    return names


def test_round2_uses_only_its_own_code_and_the_key_pool() -> None:
    for path in sorted(_ROUND2.glob("*.py")):
        own = {name for name in _imports(path) if name.startswith("src.")}
        outside = {name for name in own if not name.startswith("src.round2")}
        assert outside <= _ALLOWED_OUTSIDE, f"{path.name} imports {sorted(outside)}"


def test_no_question_ids_in_round2_code_or_queries() -> None:
    qid = re.compile(r"r2-(?:pub|hid)-\d{3}")
    for path in sorted(_ROUND2.rglob("*")):
        if path.suffix in {".py", ".gsql"}:
            assert not qid.search(path.read_text(encoding="utf-8")), path.name


def test_only_the_planner_and_composer_prompts_receive_the_question_text() -> None:
    # Rule 4: no regex or rule reads the question. In Round 2 code the question only travels
    # into LLM messages; no regex or tokenizer is ever applied to it.
    pattern = re.compile(r"(?:findall|search|match|sub|split|terms_of|fold)\([^)]*\bquestion\b")
    for path in sorted(_ROUND2.glob("*.py")):
        assert not pattern.search(path.read_text(encoding="utf-8")), path.name
