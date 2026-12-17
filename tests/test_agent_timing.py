import json

import pytest

from rac_harness.agent_timing import attempts, charged_latency, in_flight


def test_only_successful_time_and_local_overhead_are_charged():
    ok = [(1., 6., True)]
    assert charged_latency(ok, 0., 8.) == (8., 0.)
    # a 181 s timeout, then 3 s backoff, then a 5 s success
    retry = [(1., 182., False), (185., 190., True)]
    assert charged_latency(retry, 0., 191.) == pytest.approx((7., 184.))


def test_lost_receipts_parallel_success_and_window_edges():
    assert charged_latency([(1., None, False)], 0., 10.) == pytest.approx((1., 9.))
    assert charged_latency([(1., 4., False), (1.5, 6., True)], 0., 7.) == pytest.approx((6.5, .5))
    assert charged_latency([(-5., -1., False), (0., 2., True)], 0., 3.) == (3., 0.)
    assert charged_latency([(20., 30., False)], 0., 10.) == (10., 0.)
    assert charged_latency([(1., 3., False), (2., 5., False), (6., 8., True)], 0., 9.) == pytest.approx((4., 5.))


def test_ledger_reader(tmp_path):
    path = tmp_path/'ledger.jsonl'
    rows = [dict(event='request_started', is_inference=True, attempt_id='a', wall_ns=10**9),
            dict(event='request_finished', attempt_id='a', wall_ns=2*10**9, usage=dict(output_tokens=1)),
            dict(event='request_started', is_inference=False, attempt_id='m', wall_ns=3*10**9),
            dict(event='request_started', is_inference=True, attempt_id='b', wall_ns=4*10**9)]
    path.write_text('\n'.join(map(json.dumps, rows))+'\nbroken')
    assert attempts(path) == [(1., 2., True), (4., None, False)]


def test_the_request_that_issued_the_call_is_still_open_and_is_charged():
    rows = in_flight([(1., None, False)], 5.)
    assert charged_latency(rows, 0., 5.) == (5., 0.)
    # an attempt lost earlier stays excluded, the open retry is charged
    rows = in_flight([(1., None, False), (4., None, False)], 9.)
    assert charged_latency(rows, 0., 9.) == pytest.approx((6., 3.))
    # a failed attempt followed by the open one; a finished ledger is unchanged
    assert charged_latency(in_flight([(1., 3., False), (4., None, False)], 9.), 0., 9.) == pytest.approx((6., 3.))
    done = [(1., 3., True)]
    assert in_flight(done, 9.) == done
