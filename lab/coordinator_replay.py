"""Read causal coordinator snapshots at the visible replay cursor."""

import gzip
import json
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

ARCHIVE_NAME = "coordinator-replay-v1.json.gz"


@lru_cache(maxsize=2)
def _read_archive(path, _modified, _size):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        archive = json.load(handle)
    if archive["version"] != 1:
        raise ValueError("Unsupported coordinator replay archive")
    for data in archive["portfolios"].values():
        data["times"] = [point[0] for point in data["points"]]
        data["fill_times"] = [fill["available_at"] for fill in data["fills"]]
    return archive


def _portfolio(identifier, data, budget, start, candles, initial):
    times, points = data["times"], data["points"]
    start_index = bisect_right(times, start)
    start_equity, start_cash = points[start_index-1][1:] if start_index else (budget, budget)
    scale = initial/start_equity
    end = candles[-1]["close_time"] if candles else start
    end_index = bisect_right(times, end, lo=start_index)
    equity, cash = points[end_index-1][1:] if end_index else (budget, budget)
    peak, drawdown = start_equity, 0
    for _, marked, _ in points[start_index:end_index]:
        peak = max(peak, marked)
        drawdown = max(drawdown, 100*(1-marked/peak))
    history = []
    for bar in candles:
        at = bar["close_time"]
        index = bisect_right(times, at, lo=start_index, hi=end_index)
        marked = points[index-1][1] if index else budget
        history.append({"time": at, "value": marked*scale})
    first_fill = bisect_right(data["fill_times"], start)
    last_fill = bisect_right(data["fill_times"], end, lo=first_fill)
    fills = data["fills"][first_fill:last_fill]
    return {"id": identifier, "cash": cash*scale, "equity": equity*scale,
            "return_percent": 100*(equity/start_equity-1), "max_drawdown_percent": drawdown,
            "fees": sum(fill["fee"] for fill in fills)*scale, "trade_count": len(fills), "history": history,
            "fills": [{**fill, "notional": fill["notional"]*scale, "fee": fill["fee"]*scale}
                      for fill in reversed(fills[-20:])]}


def coordinator_replay(path: Path, start, candles, initial):
    try:
        stat = path.stat()
        archive = _read_archive(path, stat.st_mtime_ns, stat.st_size)
    except FileNotFoundError:
        return [], {"status": "archive_missing"}
    except (OSError, EOFError, ValueError, KeyError, TypeError):
        return [], {"status": "archive_unreadable"}
    info = {key: archive[key] for key in ("start", "end")}
    end = candles[-1]["close_time"] if candles else start
    if start < info["start"] or end > info["end"]:
        return [], {**info, "status": "outside_archive"}
    return [_portfolio(name, data, archive["budget"], start, candles, initial)
            for name, data in archive["portfolios"].items()], {**info, "status": "available"}
