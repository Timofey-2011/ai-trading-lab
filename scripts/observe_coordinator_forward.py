"""Record forward-only snapshots of the existing local virtual coordinator."""

import argparse
import json
import os
from datetime import UTC, datetime
from math import isclose
from pathlib import Path
from time import sleep

import httpx

from scripts.evaluate_futures_direction import ORIGIN
from scripts.export_coordinator_replay import build
from scripts.publish_primary_coordinator import JOINT_TREND_MODE
from scripts.evaluate_walk_forward import save_report

JOURNAL = Path('.local/coordinator-forward-observations.jsonl')
HEARTBEAT = Path('.local/coordinator-forward-monitor-status.json')
HOUR = 3600
MAX_OBSERVATION_LAG = 600
# Existing export supports this period. Stop rather than join another month incorrectly.
STOP = int(datetime(2026, 12, 31, tzinfo=UTC).timestamp()) - HOUR


def server_time():
    with httpx.Client(timeout=12) as client:
        response = client.get(f'{ORIGIN}/fapi/v1/time')
        response.raise_for_status()
    return int(response.json()['serverTime']) // 1000


def read_journal(path=JOURNAL):
    if not path.exists():
        return []
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def append_observation(record, path=JOURNAL):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def verify_recorded_points(snapshot, observed, points):
    for row in observed:
        if row['source'] != snapshot['source'] or row['strategy'] != JOINT_TREND_MODE:
            raise ValueError('Previously recorded observation uses a different source or strategy')
        past = points.get(row['cutoff_utc'])
        if past is None or not all(isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-6)
                                   for actual, expected in zip(past, (row['equity_cents'], row['virtual_cash_cents']),
                                                               strict=True)):
            raise ValueError('A previously recorded virtual equity or cash balance was revised; observation rejected')


def journal_status(observed, now):
    if not observed:
        return {'observations': 0, 'status': 'awaiting_baseline'}
    first, last = observed[0], observed[-1]
    expected_hours = (last['cutoff_utc'] - first['cutoff_utc']) // HOUR
    observed_hours = len(observed) - 1
    timely = sum(0 <= row['recorded_at_utc'] - row['cutoff_utc'] <= MAX_OBSERVATION_LAG
                 for row in observed[1:])
    return {'status': 'observed', 'observations': len(observed), 'baseline_utc': first['cutoff_utc'],
            'last_cutoff_utc': last['cutoff_utc'], 'elapsed_hours': expected_hours,
            'observed_hours': observed_hours, 'missing_hours': expected_hours - observed_hours,
            'timely_hours': timely, 'late_hours': observed_hours - timely,
            'timely_coverage_pct': 100 * timely / expected_hours if expected_hours else None,
            'unobserved_closed_hours_since_last': max(0, (now - last['cutoff_utc']) // HOUR),
            'snapshot_return_pct': 100 * (last['equity_cents'] / first['equity_cents'] - 1)}


def capture(now, path=JOURNAL):
    cutoff = now - now % HOUR
    if cutoff > STOP:
        raise ValueError('The current replay exporter does not support the next calendar period')
    observed = read_journal(path)
    if observed and cutoff <= observed[-1]['cutoff_utc']:
        return None
    snapshot = build(cutoff)
    portfolio = snapshot['portfolios'][JOINT_TREND_MODE]
    if snapshot['end'] != cutoff:
        raise ValueError('Snapshot does not end at the requested closed candle')
    points = {row[0]: row[1:] for row in portfolio['points']}
    equity, cash = points[cutoff]
    previous = observed[-1] if observed else None
    baseline = observed[0]['equity_cents'] if observed else equity
    if previous:
        verify_recorded_points(snapshot, observed, points)
    recorded_at = server_time()
    missed_hours = max(0, (cutoff - previous['cutoff_utc']) // HOUR - 1) if previous else 0
    record = {'strategy': JOINT_TREND_MODE, 'source': snapshot['source'], 'cutoff_utc': cutoff,
              'requested_at_utc': now, 'recorded_at_utc': recorded_at, 'equity_cents': equity,
              'virtual_cash_cents': cash, 'forward_return_pct': 100 * (equity / baseline - 1),
              'previous_unchanged': True if previous else None, 'verified_prior_observations': len(observed),
              'baseline': previous is None, 'missed_hours': missed_hours,
              'observed_lag_seconds': now - cutoff,
              'recorded_lag_seconds': recorded_at - cutoff,
              'late_observation': recorded_at - cutoff > MAX_OBSERVATION_LAG,
              'interval_contiguous': bool(previous and not missed_hours)}
    append_observation(record, path)
    print(json.dumps(record), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true', help='Check each new closed UTC hour until the supported period ends.')
    parser.add_argument('--status', action='store_true', help='Read journal coverage and the last monitor heartbeat.')
    args = parser.parse_args()
    if args.status:
        status = journal_status(read_journal(), int(datetime.now(UTC).timestamp()))
        if HEARTBEAT.exists():
            status['monitor'] = json.loads(HEARTBEAT.read_text(encoding='utf-8'))
        print(json.dumps(status, indent=2))
        return
    if not args.watch:
        capture(server_time())
        return
    while True:
        try:
            now = server_time()
            if now - now % HOUR > STOP:
                save_report({'state': 'completed', 'checked_at_utc': now}, HEARTBEAT)
                print('Supported calendar period ended.', flush=True)
                return
            if now % HOUR >= 90:
                capture(now)
            save_report({'state': 'running', 'checked_at_utc': now}, HEARTBEAT)
        except (httpx.HTTPError, OSError, ValueError, KeyError) as error:
            save_report({'state': 'retrying', 'checked_at_utc': int(datetime.now(UTC).timestamp()),
                         'error_type': type(error).__name__}, HEARTBEAT)
            print(f'Observation unavailable: {type(error).__name__}: {error}', flush=True)
        sleep(60)


if __name__ == '__main__':
    main()
