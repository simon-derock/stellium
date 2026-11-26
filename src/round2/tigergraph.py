# Thin TigerGraph 4.x client over plain HTTP, the same code path for local Docker and Savanna.
# GSQL statements go to /gsql/v1 with basic auth; data reads and writes go to RESTPP with a
# bearer token. Every call is timed and written to the query log, success or failure.
from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx

from src.round2.querylog import QueryLog, QueryLogEntry, utc_stamp
from src.round2.schema import GRAPH_NAME

# GSQL answers 200 even when a statement fails; these phrases are how it reports failure. An
# install summary ("succeeded: 9, skipped: 0, failed: 0") reports a zero count, not a failure.
_GSQL_FAILURE = re.compile(
    r"error|does not exist|could not be|semantic check fails|encountered \"|\bfailed\b(?!: 0\b)",
    re.IGNORECASE,
)
_GSQL_TIMEOUT_S = 900.0
_RESTPP_TIMEOUT_S = 120.0


class TigerGraphError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class TgSettings:
    host: str
    graph: str
    username: str
    password: str
    secret: str | None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> TgSettings:
        host = env.get("TG_HOST", "").strip().rstrip("/")
        if not host:
            raise TigerGraphError("TG_HOST is not set")
        return cls(
            host=host,
            graph=env.get("TG_GRAPH_NAME", "").strip() or GRAPH_NAME,
            username=env.get("TG_USERNAME", "").strip() or "tigergraph",
            password=env.get("TG_PASSWORD", ""),
            secret=env.get("TG_SECRET", "").strip() or None,
        )


def gsql_failed(output: str) -> bool:
    return _GSQL_FAILURE.search(output) is not None


def count_rows(results: object) -> int:
    # Rows returned by an installed query: the length of every list it printed, summed. Our
    # queries print one list per call, so this is that list's length.
    if not isinstance(results, list):
        return 0
    total = 0
    for block in results:
        if isinstance(block, Mapping):
            total += sum(len(value) for value in block.values() if isinstance(value, list))
    return total


class TigerGraph:
    def __init__(
        self,
        settings: TgSettings,
        *,
        log: QueryLog | None = None,
        transport: httpx.BaseTransport | None = None,
        wall: Callable[[], datetime] = lambda: datetime.now(UTC),
        perf: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.settings = settings
        self.log = log or QueryLog(None)
        self._http = httpx.Client(base_url=settings.host, transport=transport)
        self._wall = wall
        self._perf = perf
        self._token: str | None = None
        self._tag: str | None = None

    def close(self) -> None:
        self._http.close()

    @contextmanager
    def tagged(self, tag: str) -> Iterator[None]:
        # Labels log entries with the unit of work (a question, a build stage) they belong to.
        previous, self._tag = self._tag, tag
        try:
            yield
        finally:
            self._tag = previous

    def _logged[T](
        self,
        api: str,
        method: str,
        endpoint: str,
        query: str,
        params: Mapping[str, Any],
        call: Callable[[], tuple[T, int, int | None]],
    ) -> T:
        started_wall, started = self._wall(), self._perf()
        status: int | None = None
        rows: int | None = None
        error: str | None = None
        try:
            value, status, rows = call()
            return value
        except TigerGraphError as exc:
            error = str(exc)
            raise
        except httpx.HTTPError as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise TigerGraphError(error) from exc
        finally:
            elapsed = self._perf() - started
            self.log.write(
                QueryLogEntry(
                    started_at=utc_stamp(started_wall),
                    finished_at=utc_stamp(self._wall()),
                    ms=round(elapsed * 1000),
                    api=api,
                    method=method,
                    endpoint=endpoint,
                    query=query,
                    params=dict(params),
                    status=status,
                    rows=rows,
                    error=error,
                    tag=self._tag,
                )
            )

    def gsql(self, statement: str, *, check: bool = True) -> str:
        def call() -> tuple[str, int, int | None]:
            response = self._http.post(
                "/gsql/v1/statements",
                content=statement.encode("utf-8"),
                headers={"Content-Type": "text/plain"},
                auth=(self.settings.username, self.settings.password),
                timeout=_GSQL_TIMEOUT_S,
            )
            if response.status_code != 200:
                raise TigerGraphError(f"GSQL HTTP {response.status_code}")
            if check and gsql_failed(response.text):
                raise TigerGraphError(f"GSQL statement failed: {response.text.strip()[-400:]}")
            return response.text, response.status_code, None

        first_line = statement.strip().splitlines()[0] if statement.strip() else ""
        return self._logged("gsql", "POST", "/gsql/v1/statements", first_line, {}, call)

    def _bearer(self) -> dict[str, str]:
        if self._token is None:
            self._token = self._mint_token()
        return {"Authorization": f"Bearer {self._token}"}

    def _mint_token(self) -> str:
        # A secret is what Savanna issues per workspace; local installs mint from the user login.
        def call() -> tuple[str, int, int | None]:
            if self.settings.secret:
                response = self._http.post(
                    "/gsql/v1/tokens", json={"secret": self.settings.secret}, timeout=60.0
                )
            else:
                response = self._http.post(
                    "/gsql/v1/tokens",
                    json={},
                    auth=(self.settings.username, self.settings.password),
                    timeout=60.0,
                )
            body = response.json() if response.content else {}
            token = body.get("token") if isinstance(body, Mapping) else None
            if response.status_code != 200 or not token:
                # The error text can echo the secret back, so it is never copied into the log.
                raise TigerGraphError(f"token request refused (HTTP {response.status_code})")
            return str(token), response.status_code, None

        return self._logged("gsql", "POST", "/gsql/v1/tokens", "mint_token", {}, call)

    def _restpp(
        self,
        method: str,
        path: str,
        query: str,
        params: Mapping[str, Any],
        *,
        url_params: Mapping[str, Any] | None = None,
        json_body: object | None = None,
        rows_of: Callable[[Any], int | None] = count_rows,
        check: Callable[[Any], None] = lambda results: None,
    ) -> Any:
        # GET sends the logged params as the query string; POST sends a body plus url_params.
        sent = params if method == "GET" else (url_params or {})

        def call() -> tuple[Any, int, int | None]:
            response = self._http.request(
                method,
                f"/restpp{path}",
                params=dict(sent) or None,
                json=json_body,
                headers=self._bearer(),
                timeout=_RESTPP_TIMEOUT_S,
            )
            body = response.json()
            if response.status_code != 200 or body.get("error"):
                message = body.get("message", "") if isinstance(body, Mapping) else ""
                raise TigerGraphError(f"RESTPP HTTP {response.status_code}: {message}")
            results = body.get("results")
            check(results)
            return results, response.status_code, rows_of(results)

        return self._logged("restpp", method, f"/restpp{path}", query, params, call)

    def wait_ready(
        self,
        *,
        timeout_s: float = 600.0,
        poll_s: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        # A fresh container or a resuming Savanna workspace answers ping before it answers
        # queries, and an idle Savanna workspace can take minutes to resume.
        deadline = self._perf() + timeout_s
        while True:
            try:
                response = self._http.get("/api/ping", timeout=10.0)
                if response.status_code == 200:
                    return
                reason = f"HTTP {response.status_code}"
            except httpx.HTTPError as exc:
                reason = type(exc).__name__
            if self._perf() + poll_s > deadline:
                raise TigerGraphError(f"TigerGraph not ready after {timeout_s:.0f}s ({reason})")
            sleep(poll_s)

    def run_query(self, name: str, params: Mapping[str, Any]) -> list[Any]:
        # Parameters go as a JSON body: a query string would turn the space in a folded name
        # ("simone biles") into "+", which RESTPP reads literally. VERTEX parameters are passed
        # as {"id": ..., "type": ...}.
        results = self._restpp(
            "POST",
            f"/query/{self.settings.graph}/{name}",
            name,
            params,
            json_body=dict(params),
        )
        return list(results or [])

    def upsert(
        self, payload: Mapping[str, Any], *, label: str, vectors: int | None = None
    ) -> Mapping[str, Any]:
        # payload is the RESTPP upsert body ({"vertices": ..., "edges": ...}); label names the
        # batch in the log instead of copying thousands of attributes into it. An edge whose
        # endpoint was never loaded is rejected rather than silently creating an empty vertex.
        # Embeddings are written onto vertices that already exist: TigerGraph reports each such
        # update as one accepted vector plus one skipped vertex, so a vector batch is checked by
        # its accepted count instead.
        strict = {"vertex_must_exist": "true"}
        results = self._restpp(
            "POST",
            f"/graph/{self.settings.graph}",
            label,
            strict,
            url_params=strict,
            json_body=payload,
            rows_of=_upserted_rows,
            check=_nothing_skipped if vectors is None else _all_accepted(vectors),
        )
        return results[0] if isinstance(results, list) and results else {}

    def builtin(self, function: str, type_name: str = "*") -> list[Any]:
        results = self._restpp(
            "POST",
            f"/builtins/{self.settings.graph}",
            function,
            {"type": type_name},
            json_body={"function": function, "type": type_name},
            rows_of=lambda results: len(results) if isinstance(results, list) else None,
        )
        return list(results or [])


def _nothing_skipped(results: object) -> None:
    summary = results[0] if isinstance(results, list) and results else {}
    if not isinstance(summary, Mapping):
        return
    skipped = int(summary.get("skipped_vertices", 0)) + int(summary.get("skipped_edges", 0))
    if skipped:
        missing = summary.get("edge_vertices_not_exist", [])[:5]
        raise TigerGraphError(f"upsert skipped {skipped} items; missing endpoints: {missing}")


def _all_accepted(expected: int) -> Callable[[object], None]:
    def check(results: object) -> None:
        summary = results[0] if isinstance(results, list) and results else {}
        accepted = int(summary.get("accepted_vertices", 0)) if isinstance(summary, Mapping) else 0
        if accepted < expected:
            raise TigerGraphError(f"upsert accepted {accepted} of {expected} vectors")

    return check


def _upserted_rows(results: object) -> int | None:
    if isinstance(results, list) and results and isinstance(results[0], Mapping):
        accepted = results[0]
        return int(accepted.get("accepted_vertices", 0)) + int(accepted.get("accepted_edges", 0))
    return None
