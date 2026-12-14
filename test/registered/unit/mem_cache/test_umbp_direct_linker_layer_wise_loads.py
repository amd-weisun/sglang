"""Unit tests for the UMBP direct linker's layer-wise load batch."""

import threading
import unittest
from concurrent.futures import Future, ThreadPoolExecutor

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
    UMBPDirectLinker,
    _PoolRangePlan,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Client:
    """Records every RPC's keys; fails `fail_key` when read for layer group `fail_group`.

    The test linker puts a group's first layer in every range offset.
    """

    def __init__(self, fail_key=None, fail_group=None):
        self.calls = []
        self.fail_key = fail_key
        self.fail_group = fail_group
        self.lock = threading.Lock()

    def batch_get_ranges_into_ptr(self, keys, ptrs, sizes, offsets):
        with self.lock:
            self.calls.append(tuple(keys))
        group = offsets[0][0]
        return [not (key == self.fail_key and group == self.fail_group) for key in keys]


class _Counter:
    def __init__(self):
        self.completed = []
        self.failed = []

    def complete(self, counter_index, layer):
        self.completed.append(layer)

    def fail(self, counter_index, error):
        self.failed.append(error)


class _Ready:
    def synchronize(self):
        pass


class _RecordingPool:
    """Runs each submission at once, in submission order, and records it."""

    def __init__(self):
        self.submitted = []

    def submit(self, fn, *args):
        self.submitted.append((args[0][0], tuple(args[1].keys[args[5] : args[6]])))
        future = Future()
        try:
            future.set_result(fn(*args))
        except BaseException as error:
            future.set_exception(error)
        return future


def _linker(client, pool):
    """Four layers in groups of two, one pool of five pages, two pages per RPC."""
    linker = UMBPDirectLinker.__new__(UMBPDirectLinker)
    linker.num_layers = 4
    linker.layer_group = 2
    linker.pool_layers = {PoolName.KV: [0, 1, 2, 3]}
    linker.storage = type("Storage", (), {"client": client})()
    linker.layer_done_counter = _Counter()
    linker._read_pool = pool
    linker._layer_group_ranges = lambda plan, group: (
        [[group[0]]] * len(plan.keys),
        [[1]] * len(plan.keys),
        [[group[0]]] * len(plan.keys),
    )
    linker._entries_per_call = lambda sizes: 2
    return linker


def _plan():
    keys = ["a", "b", "c", "d", "e"]
    return _PoolRangePlan(PoolName.KV, keys, list(range(len(keys))), 1)


EXPECTED_READS = [("a", "b"), ("c", "d"), ("e",)] * 2  # every chunk, once per group


class TestLayerWiseLoads(CustomTestCase):
    def test_serial_reads_every_chunk_and_releases_groups_in_order(self):
        client = _Client()
        linker = _linker(client, pool=None)
        linker._run_layer_wise_batch(0, [_plan()], _Ready())
        self.assertEqual(client.calls, EXPECTED_READS)
        self.assertEqual(linker.layer_done_counter.completed, [0, 1, 2, 3])
        self.assertEqual(linker.layer_done_counter.failed, [])

    def test_pool_issues_group_by_group_in_one_fixed_order(self):
        # The same order on every rank is what lets TP ranks share a read.
        pool = _RecordingPool()
        client = _Client()
        linker = _linker(client, pool)
        linker._run_layer_wise_batch(0, [_plan()], _Ready())
        self.assertEqual(
            pool.submitted,
            [(0, ("a", "b")), (0, ("c", "d")), (0, ("e",))]
            + [(2, ("a", "b")), (2, ("c", "d")), (2, ("e",))],
        )
        self.assertEqual(linker.layer_done_counter.completed, [0, 1, 2, 3])

    def test_pool_reads_concurrently_and_still_releases_in_order(self):
        client = _Client()
        with ThreadPoolExecutor(max_workers=4) as pool:
            linker = _linker(client, pool)
            linker._run_layer_wise_batch(0, [_plan()], _Ready())
        self.assertEqual(sorted(client.calls), sorted(EXPECTED_READS))
        self.assertEqual(linker.layer_done_counter.completed, [0, 1, 2, 3])
        self.assertEqual(linker.layer_done_counter.failed, [])

    def test_a_failed_read_fails_the_batch_after_the_groups_before_it(self):
        for pool in (None, _RecordingPool()):
            client = _Client(fail_key="d", fail_group=2)
            linker = _linker(client, pool)
            linker._run_layer_wise_batch(0, [_plan()], _Ready())
            self.assertEqual(linker.layer_done_counter.completed, [0, 1])
            self.assertEqual(len(linker.layer_done_counter.failed), 1)
            self.assertRegex(
                str(linker.layer_done_counter.failed[0]), "layers=2..3: success=1/2"
            )


if __name__ == "__main__":
    unittest.main()
