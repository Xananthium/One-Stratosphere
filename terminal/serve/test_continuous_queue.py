"""BQUEUE and BQUEUEI pipe protocol with a fake engine. No model or GPU is needed."""
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server, test_parallel


FAKE_QUEUE = r'''
import sys
log = open(sys.argv[sys.argv.index("--log") + 1], "w", buffering=1)
print("INFO batch_slots=4 batch_groups=2 read_yield=1 yield_row=1 mrope_slots=1")
print("INFO continuous=1 continuous_images=1 prefill_budget=4096 prefill_cap=1024")
print("READY 65536 stop", flush=True)
pending = {}
first = None
for line in sys.stdin:
    log.write(line)
    f = line.split()
    if not f or f[0] == "QUIT":
        break
    op = f[0]
    if op == "GEN":
        n = len(f[-1].split(","))
        print(f"PP 2 {n} 3 666")
    elif op == "BYIELD":
        b = int(f[1])
        print(f"YIELDED {b} 2")
        print(f"DONE 0 {n} 3 0 cancel 0 0 0 0 0 0 0 0 2")
    elif op in ("BQUEUE", "BQUEUEI"):
        b = int(f[1])
        ids = f[-1].split(",")
        key, n = int(ids[0]), len(ids)
        pending[b] = n
        if key == 11:
            first = b
            print(f"BCTRL {b}")
            print("RESUME 1")
            print("BCTRL -1")
            print(f"BPROGRESS {b} 3 {n} 1 4.0")
        elif key == 12:
            print(f"BCTRL {b}")
            print("T 82")
            # Another admission can make progress while this one is finishing.
            print(f"BPROGRESS {first} 5 6 1 7.5")
            print(f"DONE 1 {n} 2 1 length 0 0 0 0 0 0 0 0 {n}")
            print(f"BADM {b} 0")
            print(f"BCTRL {first}")
            print("DONE 0 6 0 0 length 0 0 5 0 0 0 0 0 1")
            print(f"BADM {first} 1")
            print(f"BT {first} 81")
            print(f"BDONE {first} 1 length 1.5")
            pending.clear()
        elif key == 13:
            print(f"BPROGRESS {b} 3 {n} 0 1")
        elif key == 17:
            print(f"BCTRL {b}")
            print(f"DONE 0 {n} 1 0 length 0 0 0 0 0 0 0 0 {n}")
            print(f"BADM {b} 1")
            print(f"BT {b} {n + 70}")
            status = "preempt" if n == 6 else "stop"
            print(f"BDONE {b} 1 {status} 4.0 drafts_offered=3 drafts_accepted=2")
            pending.pop(b)
        elif key in (21, 22, 23):
            print(f"BCTRL {b}")
            if key == 21:
                print("INFO slot_trimmed=2,8192")
                print("INFO slot_evicted=3")
            if key == 23:
                print(f"INFO slot_evicted={b}")
            print(f"DONE 0 {n} 0 0 length 0 0 0 0 0 0 0 0 0")
            print(f"BADM {b} 1")
            print(f"BT {b} 91")
            print(f"BDONE {b} 1 stop 1")
            if key == 22:
                print(f"INFO slot_evicted={b}")
            pending.pop(b)
        elif key == 14:
            print(f"BCTRL {b}")
            print("ERR bad admission")
            pending.pop(b)
        else:
            print(f"BPROGRESS {b} {n-1} {n} 2 6.0")
            print(f"BCTRL {b}")
            print("T 83")
            print(f"DONE 1 {n} 1 1 length 0 0 {n-1} 0 0 0 0 0 1")
            print(f"BADM {b} 0")
            pending.pop(b)
    elif op in ("BGEN", "BGENI"):
        print("T 84")
        if " logprobs=" in line:
            print("LP -0.2")
        print("DONE 1 6 5 1 length 0 0 0 0 0 0 0 0 6")
        print(f"BADM {f[1]} 0")
    elif op == "BSTOP":
        b = int(f[1])
        if b in pending:
            print(f"BCTRL {b}")
            print(f"DONE 0 {pending.pop(b)} 0 0 cancel 0 0 3 0 0 0 0 0 0")
            print(f"BADM {b} 0")
    else:
        print("ERR unexpected command " + op)
    sys.stdout.flush()
'''


class ContinuousQueue(test_parallel.FakeEngineCase):
    def setUp(self):
        with mock.patch.object(test_parallel, "FAKE_BATCH", FAKE_QUEUE):
            self.start(4)
        self.e = self.engine

    def run_one(self, key, sampling=None):
        items = list(self.e.generate_batched([key] * 6, 1, sampling or {}, threading.Event()))
        return [x for x in items if x is not None], dict(self.e.last)

    def assert_free(self):
        self.assertFalse(any(self.e.slot_busy))
        self.assertFalse(self.e.slot_claims)
        self.assertFalse(self.e.ctl.locked())
        self.assertTrue(self.e.lines.empty())

    def test_tail_reclaim_preserves_prefix_and_forgets_evicted_owner(self):
        self.e.slot_held[2] = [11] * 10000
        self.e.slot_held[3] = [12] * 10000
        self.assertEqual(self.run_one(21)[0], [91])
        self.assertEqual(self.e.slot_held[2], [11] * 8192)
        self.e._remember_slot(2, self.e.gen, [11] * 10000)
        self.assertEqual(len(self.e.slot_held[2]), 8192)
        self.assertEqual(self.e.slot_held[3], [])
        self.assert_free()

    def test_unified_keeps_the_warm_slot_and_uses_short_hits(self):
        e = self.e
        e.info["unified"] = 1
        e.slot_busy[0] = True
        e.slot_held[2:4] = [[22] * 95000, [33] * 95000]
        self.assertEqual(e.pick_slot([44] * 1024), 1)  # empty, in the busier group
        e.slot_held[1] = [44] * 511
        e.slot_held[2] = []
        self.assertEqual(e.pick_slot([44] * 1024), 1)
        e.info["unified"] = 0
        self.assertEqual(e.pick_slot([44] * 1024), 2)  # old fixed groups still balance
        e.info["unified"] = 1
        e.slot_held[2] = [22] * 95000
        e.slot_used[:] = [3, 1, 2, 0]
        self.assertEqual(e.pick_slot([55] * 1024), 3)
        e.slot_busy[0] = False
        self.assert_free()

    def test_delayed_completion_cannot_revive_an_evicted_slot(self):
        evicted = threading.Event()

        class Observed(set):
            def add(self, b):
                super().add(b)
                evicted.set()

        self.e.slot_evicted = Observed()
        stream = self.e.generate_batched([22] * 6, 1, {}, threading.Event())
        try:
            self.assertEqual(next(t for t in stream if t is not None), 91)
            self.assertTrue(evicted.wait(3))  # pump gets INFO while consumer is suspended at BT
            self.assertEqual(list(stream), [])
            self.assertFalse(any(self.e.slot_held))
        finally:
            stream.close()
        self.assert_free()
        self.assertEqual(self.run_one(23)[0], [91])  # older eviction, then fresh BDONE
        self.assertIn([23] * 6, self.e.slot_held)
        self.assert_free()

    def test_one_shot_does_not_publish_a_hint(self):
        self.assertEqual(self.run_one(21, {"strata_checkpoint": False})[0], [91])
        self.assertIn(" ckpt=0 ", self.log.read_text())
        self.assertFalse(any(self.e.slot_held))
        self.assertEqual(self.run_one(21)[0], [91])
        self.assertIn([21] * 6, self.e.slot_held)
        self.assert_free()

    def test_reclaimed_progress_is_cleared_before_retry(self):
        live = dict(slot=10, prompt_tokens=152000)
        for done, reused, elapsed in [(147456, 65536, 100), (151552, 65536, 101), (0, 0, 101), (4096, 0, 102)]:
            self.e._queue_progress(live, f"BPROGRESS 10 {done} 152000 {reused} {elapsed}")
            self.assertEqual((live["computed"], live["prompt_read"], live["reused"], live["prefill_ms"]),
                             (done, done, reused, elapsed))

    def test_out_of_order_completion_direct_slot_and_cumulative_progress(self):
        a = self.e.generate_batched([11] * 6, 1, {}, threading.Event())
        try:
            self.assertIsNone(next(a))
            self.assertFalse(self.e.ctl.locked())
            view = next(x for x in self.e.slots_view() if x["state"] == "reading")
            self.assertEqual((view["prompt_read"], view["prefill_ms"], view["reused"]), (3, 4., 1))
            with ThreadPoolExecutor(max_workers=1) as pool:
                tokens, stats = pool.submit(self.run_one, 12).result(timeout=5)
            self.assertEqual(tokens, [82])
            self.assertEqual((stats["reused"], stats["prompt_read"], stats["prompt_ms"]), (0, 6, 2.0))
            self.assertEqual([t for t in a if t is not None], [81])
            stats = self.e.last
            self.assertEqual((stats["reused"], stats["prompt_read"], stats["prompt_ms"]), (1, 5, 7.5))
            self.assertEqual((stats["generated"], stats["decode_ms"]), (1, 1.5))
        finally:
            a.close()
        self.assert_free()

    def test_one_queue_requeues_pressure_once_without_duplicate_output(self):
        self.e.info["unified"] = 1
        result = list(self.e.generate_batched([17] * 6, 10, {}, threading.Event()))
        self.assertEqual([x for x in result if x is not None], [76, 77])
        self.assertEqual(self.e.last["drafts_offered"], 6)
        self.assertEqual(self.e.last["drafts_accepted"], 4)
        self.assert_free()

    def test_abandoned_reader_sends_only_slot_stop(self):
        a = self.e.generate_batched([13] * 6, 1, {}, threading.Event())
        self.assertIsNone(next(a))
        a.close()
        lines = self.log.read_text().splitlines()
        self.assertEqual([x.split()[0] for x in lines], ["BQUEUE", "BSTOP"])
        self.assertEqual(lines[0].split()[1], lines[1].split()[1])
        self.assert_free()

    def test_full_queue_ignores_unrelated_notifications_and_cancels_before_submission(self):
        e = self.e
        e.info["unified"] = 1
        e.slot_busy[:] = [True] * e.batch
        e.slot_claims.update(range(e.batch))
        cancel = threading.Event()
        epochs = []

        def wake(timeout=None):
            # Simulate an unrelated control notification, then caller cancellation.
            epochs.append(e.ctl_epoch)
            if len(epochs) == 2:
                cancel.set()
            return True

        with mock.patch.object(e.slot_cv, "wait", wake):
            self.assertEqual(list(e.generate_batched([15] * 6, 2, {}, cancel)), [])
        self.assertEqual(epochs, [1, 1])
        self.assertEqual((e.waiting, e.admitting), (0, 0))
        self.assertFalse(e.ctl.locked())
        self.assertEqual(e.slot_claims, set(range(e.batch)))
        self.assertTrue(all(e.slot_busy))
        self.assertEqual(self.log.read_text(), "")

    def test_cancel_waiting_for_control_frame(self):
        cancel = threading.Event()
        a = self.e.generate_batched([13] * 6, 1, {}, cancel)
        self.assertIsNone(next(a))
        cancel.set()
        self.assertEqual([x for x in a if x is not None], [])
        self.assertEqual([x.split()[0] for x in self.log.read_text().splitlines()], ["BQUEUE", "BSTOP"])
        self.assert_free()

    def test_error_is_local_and_pin_still_uses_shared_controls(self):
        with self.assertRaisesRegex(ValueError, "bad admission"):
            self.run_one(14)
        self.assert_free()
        self.assertEqual(self.run_one(15, {"strata_prefix": {"tokens": 3}})[0], [84])
        self.assertEqual(self.run_one(15)[0], [83])
        lines = self.log.read_text().splitlines()
        self.assertEqual([s.split()[0] for s in lines], ["BQUEUE", "BGEN", "BQUEUE"])
        self.assert_free()

    def test_image_control_reply_while_an_unrelated_slot_is_queued(self):
        self.e.info.pop("continuous_images")
        queued = self.e.generate_batched([13] * 6, 1, {}, threading.Event())
        try:
            self.assertIsNone(next(queued))
            def image():
                return list(self.e.generate_batched([16] * 6, 1, {}, threading.Event(), embeddings="picture"))
            with ThreadPoolExecutor(max_workers=1) as pool:
                self.assertEqual(pool.submit(image).result(timeout=5), [84])
        finally:
            queued.close()
        self.assertEqual([s.split()[0] for s in self.log.read_text().splitlines()], ["BQUEUE", "BGENI", "BSTOP"])
        self.assert_free()

    def test_restart_requires_a_new_queue_handshake(self):
        self.assertTrue(self.e.admission_policy.by_new)
        self.assertEqual(self.e.admission_policy.short_first, 4096)
        self.e.info["unified"] = 1
        script = Path(self.tmp.name) / "fake_strata.py"
        script.write_text(FAKE_QUEUE.replace('print("INFO continuous=1 continuous_images=1 prefill_budget=4096 prefill_cap=1024")', ''),
                          encoding="utf-8")
        real = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.e.restart(tries=1)
        self.assertFalse(self.e._continuous())
        self.assertFalse(self.e.admission_policy.by_new)
        self.assertEqual(self.e.admission_policy.short_first, 0)
        for key in ("continuous_images", "unified", "prefill_cap"):
            self.assertNotIn(key, self.e.info)
        self.assertEqual(self.e._prefill_budget(), 0)
        image = self.e.generate_batched([16] * 6, 1, {}, threading.Event(), embeddings="picture")
        self.assertEqual(list(image), [84])
        self.assertEqual(self.run_one(15)[0], [84])
        self.assertEqual([s.split()[0] for s in self.log.read_text().splitlines()], ["BGENI", "BGEN"])
        self.assert_free()

    def test_first_image_can_be_joined_by_text_and_decode_in_place(self):
        image = self.e.generate_batched([11] * 6, 2, {"strata_img_keys": ["ab12"]}, threading.Event(),
                                        embeddings="picture")
        try:
            self.assertIsNone(next(image))
            self.assertFalse(self.e.ctl.locked())
            with ThreadPoolExecutor(max_workers=1) as pool:
                self.assertEqual(pool.submit(self.run_one, 12).result(timeout=5)[0], [82])
            self.assertEqual([t for t in image if t is not None], [81])
            self.assertEqual(self.e.last["prompt_read"], 5)
        finally:
            image.close()
        first, second = self.log.read_text().splitlines()
        self.assertEqual(first.split()[0], "BQUEUEI")
        self.assertEqual(first.split()[2], "2")
        self.assertIn(" img_keys=ab12 ", first)
        self.assertEqual(first.split()[-2:], ["picture", "11,11,11,11,11,11"])
        self.assertEqual(second.split()[0], "BQUEUE")
        self.assert_free()

    def test_queued_image_cancel_targets_its_slot(self):
        path = Path(self.tmp.name) / "picture.sve"
        path.write_bytes(b"embeddings")
        self.svc.embeddings.path = path
        self.svc.embeddings.keys = ["ab12"]
        image = self.svc.run([13] * 6, False, None, 32, {}, threading.Event())
        try:
            self.assertEqual(next(image), ("ping", None))
            self.assertTrue(path.exists())
        finally:
            image.close()
        self.assertFalse(path.exists())
        first, stop = self.log.read_text().splitlines()
        self.assertEqual(first.split()[0], "BQUEUEI")
        self.assertEqual(first.split()[-2], str(path))
        self.assertEqual(stop.split(), ["BSTOP", first.split()[1]])
        self.assert_free()

    def test_pinned_and_logprob_images_stay_on_bgeni(self):
        for sampling, limit in (({"strata_prefix": {"tokens": 3}}, 2), ({"logprobs": True}, 1)):
            image = self.e.generate_batched([16] * 6, limit, sampling, threading.Event(), embeddings="picture")
            self.assertEqual(list(image), [84])
        self.assertEqual([s.split()[0] for s in self.log.read_text().splitlines()], ["BGENI", "BGENI"])
        self.assert_free()

    def test_solo_text_yields_to_image(self):
        text = self.e.generate_batched([15] * 6, 2, {}, threading.Event())
        self.assertIsNone(next(text))
        with ThreadPoolExecutor(max_workers=1) as pool:
            image = self.e.generate_batched([16] * 6, 2, {}, threading.Event(), embeddings="picture")
            result = pool.submit(list, image)
            try:
                deadline = time.monotonic() + 5
                while not self.e._queued_prompt_waiting() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(self.e._queued_prompt_waiting())
                self.assertEqual([t for t in text if t is not None], [83])
                self.assertEqual([t for t in result.result(timeout=5) if t is not None], [83])
            finally:
                text.close()
        self.assertEqual([s.split()[0] for s in self.log.read_text().splitlines()],
                         ["GEN", "BYIELD", "BQUEUE", "BQUEUEI"])
        self.assert_free()

    def test_solo_yields_to_longer_prompt_and_resumes_in_its_own_slot(self):
        a = self.e.generate_batched([15] * 6, 2, {}, threading.Event())
        original = self.e._queued_prompt_waiting
        newcomer = server.WaitEntry(40000, time.monotonic(), True, queue_cancel=threading.Event())

        def arrival():
            with self.e.slot_cv:
                self.e.wait_lens.append(newcomer)
                try:
                    return original()
                finally:
                    self.e.wait_lens.remove(newcomer)

        with mock.patch.object(self.e, "_queued_prompt_waiting", arrival):
            self.assertEqual([t for t in a if t is not None], [83])
        lines = self.log.read_text().splitlines()
        self.assertEqual([s.split()[0] for s in lines], ["GEN", "BYIELD", "BQUEUE"])
        self.assertEqual(lines[1].split()[1], lines[2].split()[1])
        self.assertEqual(self.e.last["reused"], 0)
        self.assertEqual(self.e.last["prompt_read"], 6)
        self.assertEqual(self.e.last["prompt_ms"], 10.)
        self.assert_free()
