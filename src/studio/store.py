"""Durable JSON metadata store for Studio resources.

One JSON document per resource kind (datasets, jobs, packages, endpoints, monitoring)
is rewritten atomically (temp file + fsync + os.replace) under a process-wide lock.
This is deliberately simple: Studio is designed to run as a single API worker, the
same deployment model as the original SmartRetrain runtime.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

KINDS = ("datasets", "jobs", "packages", "endpoints", "monitoring", "comparisons")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


class NotFound(KeyError):
    pass


class StudioStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.lock = threading.RLock()
        for sub in ("datasets", "artifacts", "batches"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict[str, Any]] = {}
        for kind in KINDS:
            self._cache[kind] = self._load(kind)

    # ------------------------------------------------------------------ files
    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def _file(self, kind: str) -> Path:
        return self.root / f"{kind}.json"

    def _load(self, kind: str) -> dict[str, Any]:
        f = self._file(kind)
        if not f.exists():
            return {}
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _flush(self, kind: str) -> None:
        data = json.dumps(self._cache[kind], indent=1, default=str)
        fd, tmp = tempfile.mkstemp(prefix=f".{kind}-", suffix=".tmp", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self._file(kind))
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    # -------------------------------------------------------------------- CRUD
    def put(self, kind: str, record: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            self._cache[kind][record["id"]] = copy.deepcopy(record)
            self._flush(kind)
            return copy.deepcopy(record)

    def get(self, kind: str, rid: str) -> dict[str, Any]:
        with self.lock:
            if rid not in self._cache[kind]:
                raise NotFound(f"{kind[:-1].capitalize()} '{rid}' not found.")
            return copy.deepcopy(self._cache[kind][rid])

    def find(self, kind: str, rid: str) -> Optional[dict[str, Any]]:
        with self.lock:
            rec = self._cache[kind].get(rid)
            return copy.deepcopy(rec) if rec is not None else None

    def list(self, kind: str, where: Optional[Callable[[dict], bool]] = None) -> list[dict[str, Any]]:
        with self.lock:
            items = [copy.deepcopy(r) for r in self._cache[kind].values() if where is None or where(r)]
        items.sort(key=lambda r: r.get("created_at", ""), reverse=True)
        return items

    def update(self, kind: str, rid: str, fn: Callable[[dict], None]) -> dict[str, Any]:
        """Apply ``fn`` to the stored record in place and persist it atomically."""
        with self.lock:
            if rid not in self._cache[kind]:
                raise NotFound(f"{kind[:-1].capitalize()} '{rid}' not found.")
            rec = self._cache[kind][rid]
            fn(rec)
            rec["updated_at"] = utc_now()
            self._flush(kind)
            return copy.deepcopy(rec)

    def delete(self, kind: str, rid: str) -> None:
        with self.lock:
            if self._cache[kind].pop(rid, None) is None:
                raise NotFound(f"{kind[:-1].capitalize()} '{rid}' not found.")
            self._flush(kind)
