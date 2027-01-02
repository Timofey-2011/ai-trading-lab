"""Bounded, append-only research archive of public market observations."""

import gzip
import json
import time
from collections import Counter
from pathlib import Path


def _replace(source, target):
    # Windows sync or antivirus software can briefly hold a newly written file.
    for attempt in range(6):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.05 * (attempt + 1))


class DepthContinuity:
    """Check aggregate depth update ranges, without inferring individual orders."""

    def __init__(self, max_pending=1000):
        self.max_pending = max_pending
        self.pending = []
        self.last_id = None

    def observe(self, first, last):
        if type(first) is not int or type(last) is not int or first < 0 or first > last:
            raise ValueError("Invalid depth update range")
        if self.last_id is None:
            if len(self.pending) >= self.max_pending:
                self.pending = [(first, last)]
                return "buffer_reset"
            self.pending.append((first, last))
            return "awaiting_snapshot"
        if last <= self.last_id:
            return "stale"
        if first > self.last_id + 1:
            self.last_id = None
            self.pending = [(first, last)]
            return "gap"
        self.last_id = last
        return "continuous"

    def initialize(self, snapshot_id):
        if type(snapshot_id) is not int or snapshot_id < 0:
            raise ValueError("Invalid snapshot update ID")
        if not self.pending:
            return "awaiting_event"
        if snapshot_id + 1 < self.pending[0][0]:
            return "snapshot_behind"
        last = snapshot_id
        for index, (first, final) in enumerate(self.pending):
            if final <= last:
                continue
            if first > last + 1:
                self.pending = self.pending[index:]
                return "gap"
            last = final
        self.last_id = last
        self.pending.clear()
        return "initialized"


class EventArchive:
    """Write compressed immutable chunks with an explicit uncompressed byte budget."""

    def __init__(self, directory, source, max_bytes, chunk_records=5000, chunk_seconds=60):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.source = source
        self.max_bytes = max_bytes
        self.chunk_records = chunk_records
        self.chunk_seconds = chunk_seconds
        self.started_ns = time.time_ns()
        self.raw_bytes = 0
        self.counts = Counter()
        self.status_counts = Counter()
        self.chunks = []
        self.handle = None
        self.partial = None
        self.chunk_count = 0
        self.chunk_started = 0.0
        self.reason = "collecting"
        self._manifest()

    def _manifest(self):
        manifest = {
            "schema": "public-spot-market-events-v1",
            "source": self.source,
            "started_ns_utc": self.started_ns,
            "updated_ns_utc": time.time_ns(),
            "status": self.reason,
            "uncompressed_bytes": self.raw_bytes,
            "max_uncompressed_bytes": self.max_bytes,
            "counts": dict(self.counts),
            "status_counts": dict(self.status_counts),
            "chunks": self.chunks,
        }
        temporary = self.directory / "manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        _replace(temporary, self.directory / "manifest.json")

    def _finish_chunk(self):
        if self.handle is None:
            return
        self.handle.close()
        final = self.partial.with_suffix("")
        _replace(self.partial, final)
        self.chunks.append({"file": final.name, "records": self.chunk_count, "bytes": final.stat().st_size})
        self.handle = None
        self._manifest()

    def write(self, kind, payload, *, received_ns=None, **metadata):
        record = {
            "kind": kind,
            "received_ns_utc": received_ns if received_ns is not None else time.time_ns(),
            **metadata,
            "payload": payload,
        }
        line = (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        if self.raw_bytes + len(line) > self.max_bytes:
            self.reason = "byte_limit"
            return False
        now = time.monotonic()
        if self.handle is not None and (self.chunk_count >= self.chunk_records or now - self.chunk_started >= self.chunk_seconds):
            self._finish_chunk()
        if self.handle is None:
            self.partial = self.directory / f"{len(self.chunks):06d}.jsonl.gz.partial"
            self.handle = gzip.open(self.partial, "xb", compresslevel=1)
            self.chunk_count = 0
            self.chunk_started = now
        self.handle.write(line)
        self.chunk_count += 1
        self.raw_bytes += len(line)
        self.counts[kind] += 1
        if "status" in metadata:
            self.status_counts[f"{kind}:{metadata['status']}"] += 1
        return True

    def close(self, reason="finished"):
        if self.reason != "byte_limit":
            self.reason = reason
        if self.handle is not None:
            self._finish_chunk()
        else:
            self._manifest()
