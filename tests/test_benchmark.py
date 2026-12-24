"""
Tests for Stage 0. They run on the CPU, so no GPU is needed.

    python -m pytest tests/test_bench.py -v
"""

import time
from unittest import mock

import pytest

from benchmarks import bench


# ---------------------------------------------------------------------------
# time_call
# ---------------------------------------------------------------------------
def test_time_call_measures_sleep():
    t = bench.time_call(lambda: time.sleep(0.05), use_cuda=False)
    assert 0.045 <= t <= 0.2


def test_time_call_returns_seconds_not_ms():
    t = bench.time_call(lambda: None, use_cuda=False)
    assert 0 <= t < 0.01


def test_time_call_cpu_never_touches_cuda():
    with mock.patch.object(bench.torch.cuda, "synchronize") as sync:
        bench.time_call(lambda: None, use_cuda=False)
    sync.assert_not_called()


def test_time_call_synchronizes_before_and_after():
    events = []
    with mock.patch.object(bench.torch.cuda, "synchronize", side_effect=lambda: events.append("sync")):
        bench.time_call(lambda: events.append("fn"), use_cuda=True)
    assert events == ["sync", "fn", "sync"]


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------
def test_benchmark_call_count():
    calls = []
    bench.benchmark(lambda: calls.append(1), warmup=3, repeats=7, use_cuda=False)
    assert len(calls) == 10


def test_benchmark_returns_median_and_ignores_warmup():
    fake_times = iter([0.10, 0.11, 0.50, 0.10, 0.12])
    with mock.patch.object(bench, "time_call", side_effect=lambda fn, use_cuda=True: next(fake_times)):
        result = bench.benchmark(lambda: None, warmup=2, repeats=5, use_cuda=False)
    assert result == pytest.approx(0.11)


def test_benchmark_warmup_is_not_timed():
    timed = []
    with mock.patch.object(bench, "time_call", side_effect=lambda fn, use_cuda=True: timed.append(1) or 0.1):
        bench.benchmark(lambda: None, warmup=4, repeats=3, use_cuda=False)
    assert len(timed) == 3


def test_benchmark_zero_warmup_allowed():
    calls = []
    bench.benchmark(lambda: calls.append(1), warmup=0, repeats=2, use_cuda=False)
    assert len(calls) == 2


@pytest.mark.parametrize("warmup,repeats", [(0, 0), (1, -1), (-1, 3)])
def test_benchmark_invalid_args(warmup, repeats):
    with pytest.raises(ValueError):
        bench.benchmark(lambda: None, warmup=warmup, repeats=repeats, use_cuda=False)


# ---------------------------------------------------------------------------
# compute_metrics
# ---------------------------------------------------------------------------
def test_compute_metrics_example_1():
    m = bench.compute_metrics(0.020, 0.655, 128, 1)
    assert set(m) == {"ttft_ms", "tpot_ms", "tokens_per_s"}
    assert m["ttft_ms"] == pytest.approx(20.0)
    assert m["tpot_ms"] == pytest.approx(5.0)
    assert m["tokens_per_s"] == pytest.approx(128 / 0.655)


def test_compute_metrics_example_2_batched():
    m = bench.compute_metrics(0.030, 0.330, 101, 4)
    assert m["ttft_ms"] == pytest.approx(30.0)
    assert m["tpot_ms"] == pytest.approx(3.0)
    assert m["tokens_per_s"] == pytest.approx(4 * 101 / 0.330)


def test_compute_metrics_two_tokens():
    m = bench.compute_metrics(0.010, 0.015, 2, 1)
    assert m["tpot_ms"] == pytest.approx(5.0)


@pytest.mark.parametrize(
    "t_first,t_total,n,b",
    [
        (0.02, 0.5, 1, 1),     # n_tokens < 2
        (0.02, 0.5, 0, 1),
        (0.5, 0.5, 10, 1),     # t_total == t_first
        (0.6, 0.5, 10, 1),     # t_total < t_first
        (0.0, 0.5, 10, 1),     # non-positive time
        (-0.1, 0.5, 10, 1),
        (0.02, 0.5, 10, 0),    # batch_size < 1
    ],
)
def test_compute_metrics_invalid(t_first, t_total, n, b):
    with pytest.raises(ValueError):
        bench.compute_metrics(t_first, t_total, n, b)


# ---------------------------------------------------------------------------
# measure_peak_memory_mb (GPU calls are mocked)
# ---------------------------------------------------------------------------
def test_measure_peak_memory_order_and_units():
    events = []
    cuda = bench.torch.cuda
    with mock.patch.object(cuda, "reset_peak_memory_stats", side_effect=lambda *a, **k: events.append("reset")), \
         mock.patch.object(cuda, "synchronize", side_effect=lambda *a, **k: events.append("sync")), \
         mock.patch.object(cuda, "max_memory_allocated", side_effect=lambda *a, **k: events.append("read") or 512 * 1024 * 1024):
        mb = bench.measure_peak_memory_mb(lambda: events.append("fn"))

    assert mb == pytest.approx(512.0)
    assert events.index("reset") < events.index("fn")
    assert events.index("fn") < events.index("read")
    assert "sync" in events[events.index("fn"):events.index("read")]
