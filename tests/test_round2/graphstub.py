# A scripted TigerGraph for tool tests: installed-query names map to functions of the posted
# parameters, so a test states exactly which rows the graph returns.
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

import httpx

from src.round2.tigergraph import TgSettings, TigerGraph
from src.round2.trace import Tracer

Responder = Callable[[Mapping[str, Any]], list[Any]]


def stub_tracer(queries: Mapping[str, Responder]) -> Tracer:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/gsql/v1/tokens":
            return httpx.Response(200, json={"token": "t"})
        name = request.url.path.rsplit("/", 1)[-1]
        params = json.loads(request.content or b"{}")
        if name not in queries:
            return httpx.Response(200, json={"error": True, "message": f"no query {name}"})
        return httpx.Response(200, json={"error": False, "results": queries[name](params)})

    tg = TigerGraph(
        TgSettings("http://tg", "StelliumR2", "u", "p", None), transport=httpx.MockTransport(handle)
    )
    return Tracer(tg, None)


def event(
    event_id: str,
    name: str,
    year: int,
    *,
    sport: str = "Judo",
    season: str = "Summer",
    gender: str = "men",
    series: str = "",
    nations: int = -1,
    competitors: int = -1,
    unawarded: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "v_id": event_id,
        "v_type": "Event",
        "attributes": {
            "event_id": event_id,
            "name": name,
            "sport": sport,
            "year": year,
            "season": season,
            "gender": gender,
            "@series_id": series or name.casefold(),
            "competitors": competitors,
            "nations": nations,
            "venue": "",
            "dates": "",
            "unawarded": list(unawarded),
        },
    }


def medal(
    event_id: str, colour: str, noc: str, holder: str, *, slot: int = 1, team: bool = False
) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "colour": colour,
        "slot": slot,
        "noc": noc,
        "holder": holder,
        "team": team,
    }
