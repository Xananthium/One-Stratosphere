"""Local regression checks for RTX 3090 profiles."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from one_profile import ROOT, write_profile
from serve import server


class OneProfile(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.model = self.out / "iq3_s-00001-of-00002.gguf"
        self.table = self.out / "iq3_s-00002-of-00002.gguf"

    def make(self):
        self.config = write_profile(self.out, self.model, self.table)
        return json.loads(self.config.read_text())

    def test_one_stream_limit_and_automatic_groups(self):
        cfg = self.make()
        self.assertEqual(cfg["gpu"], [0, 1, 2])
        self.assertEqual(cfg["layer_split"], "17,34")
        self.assertEqual(cfg["drafting"], "mtp")
        self.assertEqual(server.parallel_slots(cfg), 16)
        self.assertEqual(server.parallel_args(cfg, cfg["args"]), ["--batch", "16"])
        self.assertNotIn("--batch-groups", cfg["args"])
        self.assertEqual(cfg["args"].count("--prefill"), 1)
        self.assertEqual(cfg["args"][cfg["args"].index("--prefill") + 1], "auto")
        self.assertEqual(cfg["env"]["STRATA_SLOT_KV_POOL_MIB"], "7320")
        self.assertEqual(Path(cfg["exe"]), ROOT / "build/one-engine")
        self.assertNotIn("vision", cfg)

    def test_two_cards_share_weights_but_keep_separate_settings_and_learning(self):
        three = self.make()
        path = write_profile(self.out, self.model, self.table, cards=2)
        self.assertEqual(path.name, "server-2x3090.json")
        two = json.loads(path.read_text())
        self.assertEqual(two["gpu"], [0, 1])
        self.assertEqual(two["layer_split"], "auto")
        self.assertEqual(server.parallel_slots(two), 10)
        self.assertEqual(two["args"][two["args"].index("--conversation-cache-slots") + 1], "10")
        self.assertNotEqual(two["expert_profile_save"], three["expert_profile_save"])
        self.assertNotEqual(two["env"]["STRATA_SELECT_PROFILE"], three["env"]["STRATA_SELECT_PROFILE"])
        for cfg in (two, three):
            self.assertEqual(cfg["env"]["STRATA_SELECT_LEARNED"], "1")
            self.assertEqual(cfg["env"]["STRATA_SELECT_TWO_PASS_MIN"], "8192")
        self.assertEqual(self.make(), three)

    def test_shard_names_and_vision(self):
        target = self.out / "blob"
        target.touch()
        self.model.symlink_to(target)
        self.model.with_name("mmproj-Qwen3.8-Flash-Next-BF16.gguf").touch()
        cfg = self.make()
        for key, path in (("--native", self.model), ("--ple-gguf", self.table)):
            self.assertEqual(cfg["args"][cfg["args"].index(key) + 1], str(path))
        self.assertEqual(cfg["vision"]["model"], str(self.model))
        self.assertEqual(cfg["args"].count("--vision"), 1)
        encoder = cfg["vision"]["exe"]
        self.assertEqual(Path(encoder), ROOT / "build-vision/bin/one-vision")
        cpu = server.vision_reader.cpu_fallback(cfg["vision"], same_program=True)
        self.assertEqual(cpu, {**cfg["vision"], "gpu": False})
        self.assertFalse(server.vision_on_demand_by_default(cfg))

    def test_preserve_local_config_and_choose_learned_profile(self):
        cfg = self.make()
        bootstrap = Path(cfg["args"][cfg["args"].index("--expert-profile") + 1])
        learned = Path(cfg["expert_profile_save"])
        self.assertEqual(server.profile_shape(bootstrap), (48, 512))
        learned.write_bytes(bootstrap.read_bytes())
        cfg["parallel"] = 8
        self.config.write_text(json.dumps(cfg))
        self.assertEqual(self.make(), cfg)
        args = server.learned_profile_args(cfg, cfg["args"])
        for flag in ("--expert-profile", "--expert-profile-save"):
            self.assertEqual(args[args.index(flag) + 1], str(learned))


if __name__ == "__main__":
    unittest.main()
