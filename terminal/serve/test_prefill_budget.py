"""Host-only tests for engines advertising INFO prefill_budget (run from terminal/)."""
import queue
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server, test_continuous_queue, test_parallel, test_read_yield
from serve.test_admit_order import admission_policy, engine_without_process


def scheduler():
    return admission_policy(short_first=8192, max_wait_s=45.0, by_new=True)


class BudgetRules(unittest.TestCase):
    def setUp(self):
        policy = scheduler()
        policy.start()
        self.addCleanup(policy.stop)
        self.e = engine_without_process(4)
        self.e.info = {"prefill_budget": 4096, "prefill_cap": 1024}

    def waiting(self, tokens, age):
        entry = server.WaitEntry(tokens, time.monotonic() - age, True)
        self.e.wait_lens.append(entry)
        return entry

    def test_single_chunk_uses_physical_limit_and_preserves_fifo(self):
        self.waiting(1025, 4)
        first = self.waiting(1024, 3)
        self.waiting(32, 2)
        self.assertIs(self.e._admit_next(), first)
        self.assertEqual(self.e._prefill_budget(), 4096)

    def test_aged_request_precedes_fresh_single_chunk(self):
        self.waiting(128, 3)
        due = self.waiting(30000, 60)
        self.waiting(20, 55)
        self.assertIs(self.e._admit_next(), due)

    def test_older_engine_uses_advertised_budget_or_fifo(self):
        self.e.info.pop("prefill_cap")
        first = self.waiting(5000, 3)
        small = self.waiting(200, 2)
        self.assertIs(self.e._admit_next(), small)
        self.e.info.clear()
        self.assertIs(self.e._admit_next(), first)

    def test_pause_leaves_a_slot_for_short_arrival(self):
        e = self.e
        e.info.update(read_yield=1, yield_row=2)
        e.slot_busy[:] = [True, True, True, False]
        e.slot_order = list(range(4))
        e.slot_used = [0] * 4
        e.slot_held = [[] for _ in range(4)]
        with admission_policy(yield_short=128), e.slot_cv:
            self.assertIsNone(e._yield_park_pick(0, []))
            self.assertEqual(e._yield_park_pick(1, []), 1)
            e.slot_busy[2] = False
            self.assertEqual(e._yield_park_pick(0, []), 3)
            e.slot_busy[:] = [True] * 4
            self.assertIsNone(e._yield_park_pick(1, []))

    def test_resume_does_not_inherit_other_progress(self):
        e = self.e
        e.progress, e.reused = (118278, 118279), 118130
        cancel = threading.Event()
        cancel._strata_request_id = "resumed"
        lines = queue.Queue()
        lines.put("RESUME 50684")
        lines.put("PP 54780 62426 120 34000")
        read = e._control(cancel, lambda _: None, lines_q=lines)
        before = []
        get = lines.get
        def observe(**kw):
            before.append((e.progress, e.reused))
            return get(**kw)
        with mock.patch.object(lines, "get", observe):
            next(read)
        self.assertEqual(before, [(None, 0), (None, 50684)])
        self.assertEqual(e.progress_owner, "resumed")
        self.assertEqual(e.reused, 50684)
        self.assertEqual(e.progress, (54780, 62426))
        read.close()


class BudgetAdmission(test_parallel.FakeEngineCase):
    def check_cancel_while_paused(self, *, solo, row, capable=True):
        with scheduler(), admission_policy(yield_short=128), \
                mock.patch.object(test_parallel, "FAKE_BATCH", test_read_yield.FAKE_YIELD):
            self.start(4, more=["--read-yield", str(row)])
            e = self.engine
            if capable:
                e.info.update(prefill_budget=1024)
            cancel = threading.Event()
            take, send = e._take_control, e._send
            sent = []

            def stop_on_pause(*args, **kw):
                if kw.get("after_epoch") is not None:
                    cancel.set()
                    return False
                return (yield from take(*args, **kw))

            def record(line):
                sent.append(line)
                if line.startswith("BUNPARK "):
                    b = int(line.split()[1])
                    self.assertFalse(e.slot_cv._is_owned())
                    self.assertTrue(e.slot_busy[b])
                    self.assertIn(b, e.slot_claims)
                    return  # one-way, no reply on the shared pipe
                send(line)

            with mock.patch.object(e, "_send", record), mock.patch.object(e, "_take_control", stop_on_pause), \
                    mock.patch.object(e, "_shorter_waiting", return_value=True):
                list(e.generate_batched([9]*1536, 16 if solo else 1, {}, cancel))
            self.assertTrue(cancel.is_set())
            asked = [x.split()[1] for x in sent if x.startswith("BYIELD ")]
            self.assertEqual(len(asked), 1)
            self.assertEqual([x.split()[1] for x in sent if x.startswith("BUNPARK ")], asked if capable else [])
            self.assertFalse(e.ctl.locked())
            self.assertFalse(any(e.slot_busy))

    def test_cancel_solo_park(self):
        self.check_cancel_while_paused(solo=True, row=2)

    def test_cancel_while_parked_in_another_slot(self):
        self.check_cancel_while_paused(solo=False, row=2)

    def test_cancel_while_parked_in_own_slot(self):
        self.check_cancel_while_paused(solo=False, row=1)

    def test_legacy_never_receives_unpark(self):
        self.check_cancel_while_paused(solo=False, row=1, capable=False)

    def test_queued_prefix_warms_before_unified_submission(self):
        # A cached follow-up fits in a single chunk after a prefix arrives.
        # Only the engine decides how many requests share a prefill step.
        with scheduler(), mock.patch.object(test_parallel, "FAKE_BATCH", test_continuous_queue.FAKE_QUEUE):
            self.start(4)
            e = self.engine
            e.info["unified"] = 1
            prompts = [[34]*1050, [31]*2049, [32]*500, [33]*523]
            cancels = [threading.Event() for _ in prompts]
            with ThreadPoolExecutor(max_workers=4) as pool:
                with e.ctl:
                    jobs = []
                    for i, ids in enumerate(prompts):
                        jobs.append(pool.submit(list, e.generate_batched(ids, 1, {}, cancels[i])))
                        end = time.monotonic() + 3
                        while e.waiting < i + 1 and time.monotonic() < end:
                            time.sleep(.005)
                        self.assertEqual(e.waiting, i + 1)
                    e._admit_estimate().note(prompts[1][:-1])
                try:
                    for job in jobs:
                        self.assertEqual([x for x in job.result(timeout=10) if x is not None], [83])
                finally:
                    for c in cancels:
                        c.set()
            lines = [s.split() for s in self.log.read_text().splitlines()]
            self.assertEqual([line[0] for line in lines], ["BQUEUE"] * 4)
            self.assertEqual([len(line[-1].split(",")) for line in lines], [2049, 500, 523, 1050])
            self.assertFalse(any(e.slot_busy))
            self.assertFalse(e.ctl.locked())


if __name__ == "__main__":
    unittest.main()
