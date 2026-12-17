"""Agent-side latency charged to the real-time clock.

A tool call leaves the agent while its model request is still streaming, so live
timing has to count the newest unfinished attempt as successful.

Failed attempts (no usage receipt) and the wait until the next successful attempt
starts are network faults: they are logged separately and never charged.
"""
import json
from pathlib import Path


def attempts(path):
    """[(start_s, end_s or None, succeeded)] for inference attempts, in start order."""
    started, finished = {}, {}
    for line in Path(path).read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get('event') == 'request_started' and row.get('is_inference'):
            started[row['attempt_id']] = row['wall_ns']/1e9
        elif row.get('event') == 'request_finished':
            finished[row['attempt_id']] = (row['wall_ns']/1e9, bool(row.get('usage')))
    result = []
    for key, begin in started.items():
        end, ok = finished.get(key, (None, False))
        result.append((begin, end, ok))
    return sorted(result, key=lambda r: r[0])


def in_flight(rows, now):
    """The newest unfinished attempt is the one whose reply issued the current call."""
    rows = list(rows)
    if rows and rows[-1][1] is None:
        rows[-1] = (rows[-1][0], now, True)
    return rows


def charged_latency(rows, begin, end):
    """(charged_s, excluded_s) between receiving a result and sending the next call."""
    good = [(a, b) for a, b, ok in rows if ok]
    faults = []
    for a, b, ok in rows:
        if ok or a >= end:
            continue
        later = [g for g, _ in good if g >= a]
        # A fault lasts until a successful attempt starts, or until the call was sent.
        stop = min(later) if later else end
        faults.append((max(a, begin), min(stop, end)))
    # Time covered by an overlapping successful attempt is real inference.
    excluded, cursor = 0., begin
    for a, b in sorted(f for f in faults if f[1] > f[0]):
        a = max(a, cursor)
        if b <= a:
            continue
        piece = b-a
        merged = a
        for g0, g1 in sorted(good):
            g0, g1 = max(g0, merged), min(g1, b)
            if g1 > g0:
                piece -= g1-g0
                merged = g1
        excluded += max(0., piece)
        cursor = b
    return max(0., end-begin-excluded), excluded
