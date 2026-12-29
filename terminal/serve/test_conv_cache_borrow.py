"""Conversation cache counters across one-GPU, split and paged slot engines."""
import os
import tempfile
import unittest


class ConvCacheBorrowLines(unittest.TestCase):
    def poll(self, lines):
        from serve.server import ConvCacheLog
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "engine.log")
            with open(path, "w") as f:
                f.write("\n".join(lines) + "\n")
            return ConvCacheLog().poll(path, 0)

    def test_borrow_and_donor_restore_lines_count_as_restores(self):
        st = self.poll([
            "strata serve: conversation cache: parked 131444 tokens in 1.3 ms; parked=1 bytes=3576173496 evictions=0 x=1",
            "strata serve: conversation cache: restored 131444 tokens (live) in 173.7 ms; parked=0 bytes=2006374744",
            "strata serve: conversation cache: restored 137289 of 137289 tokens (live) in 203.1 ms; parked=12 bytes=83",
            "strata serve: conversation cache: restored 22357 of 24415 tokens (checkpoint) in 196.8 ms; parked=12 "
            "bytes=94 (borrow failed (copy), taken)",
            "strata serve: conversation cache: borrowed 8192 of a parked 31259-token conversation (checkpoint) in 113.1 "
            "ms; parked=152 bytes=102793092240 checkpoints=1 borrowed=1",
            "strata serve: conversation cache: skip parking (702 tokens, below the 1024 minimum; parked=9)",
            "strata serve: conversation cache: evicted 10 parked conversations to admit this snapshot (1220 MiB plus "
            "16384 MiB floor)",
        ])
        self.assertEqual(st["parks"], 1)
        self.assertEqual(st["restores"], 4)
        self.assertEqual(st["borrows"], 1)
        self.assertEqual((st["parked"], st["bytes"]), (152, 102793092240))
        self.assertEqual((st["last_event"], st["last_tokens"]), ("borrowed", 8192))

    def test_reused_bytes_and_resident_prefix(self):
        st = self.poll([
            "strata serve: conversation cache: parked 8000 tokens from slot 0 in 4.0 ms; parked=1 bytes=999 "
            "evictions=0 snapshot_bytes=999 reused_kv_bytes=301",
            "strata serve: conversation cache: skipped 8050 tokens; parked=1 bytes=999 evictions=0 reused_kv_bytes=99",
            "strata serve: conversation cache: restored 7900 of 8000 tokens from RAM directly into slot 2 in 2.3 ms; "
            "parked=0 bytes=555 gpu_prefix=6400",
            "strata serve: conversation cache: borrowed 2800 of 7800 tokens from RAM directly into slot 5 in 1.2 ms; "
            "parked=1 bytes=999 gpu_prefix=1024",
        ])
        self.assertEqual((st["parks"], st["restores"], st["borrows"]), (1, 2, 1))
        self.assertEqual((st["reused_kv_bytes"], st["gpu_prefix_tokens"]), (301, 7424))

    def test_upstream_borrow_line_counts(self):
        st = self.poll([
            "strata serve: conversation cache: borrowed 5120 tokens from a parked conversation, which stays parked, in "
            "41.0 ms; parked=3 bytes=7340032 borrowed=2",
            "strata serve: conversation cache: cannot borrow from a parked conversation (gone)",
            "strata serve: conversation cache: no room beside the parked conversation this request starts with; taking "
            "it instead of borrowing",
        ])
        self.assertEqual((st["restores"], st["borrows"]), (1, 1))
        self.assertEqual((st["parked"], st["bytes"]), (3, 7340032))
        self.assertEqual((st["last_event"], st["last_tokens"]), ("borrowed", 5120))


if __name__ == "__main__":
    unittest.main()
