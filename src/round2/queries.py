# The installed GSQL queries the agent's tools call, one .gsql file per query in queries/.
# Installing compiles them on the server, so answering only sends names and parameters.
from __future__ import annotations

import re
from pathlib import Path

from src.round2.schema import GRAPH_NAME
from src.round2.tigergraph import TigerGraph

QUERY_DIR = Path(__file__).with_name("queries")
_HEADER = re.compile(r"CREATE OR REPLACE QUERY (\w+)\(")


def query_sources(directory: Path = QUERY_DIR) -> dict[str, str]:
    # File name and declared query name must agree, so a renamed file cannot install a
    # query under a name the tools never call.
    sources: dict[str, str] = {}
    for path in sorted(directory.glob("*.gsql")):
        text = path.read_text(encoding="utf-8")
        declared = _HEADER.findall(text)
        if declared != [path.stem]:
            raise ValueError(f"{path.name} must declare exactly one query named {path.stem}")
        sources[path.stem] = text
    return sources


def install_queries(tg: TigerGraph, sources: dict[str, str] | None = None) -> list[str]:
    sources = sources if sources is not None else query_sources()
    graph = tg.settings.graph
    bodies = [
        text.replace(f"FOR GRAPH {GRAPH_NAME}", f"FOR GRAPH {graph}") for text in sources.values()
    ]
    tg.gsql(f"USE GRAPH {graph}\n" + "\n".join(bodies))
    names = sorted(sources)
    tg.gsql(f"USE GRAPH {graph}\nINSTALL QUERY {', '.join(names)}")
    return names
