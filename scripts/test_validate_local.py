"""Regression checks for the offline interop validator, without models or a GPU."""

from pathlib import Path
import math
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from validate_local import BLOCK, RATE, check_stream_header, compare, run, tone


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tsac-validator-")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.frames = 4 * BLOCK

    def stereo(self, name, freqs, amp=7000):
        path = self.folder / name
        pcm = [round(amp * math.sin(2 * math.pi * f * i / RATE))
               for i in range(self.frames) for f in freqs]
        with wave.open(str(path), "wb") as wav:
            wav.setparams((2, 2, RATE, self.frames, "NONE", "not compressed"))
            wav.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))
        return path

    def test_known_tone_order_with_official_pcm_tolerance(self):
        ref = self.folder / "ref.wav"
        tone(ref, 2, self.frames)
        lower_gain = self.stereo("reference.wav", (440, 659), amp=4000)
        compare(ref, lower_gain, 2, self.frames, strict=False, tone_order=True)
        with self.assertRaisesRegex(ValueError, "PCM differences"):
            compare(ref, lower_gain, 2, self.frames, strict=True, tone_order=True)
        swapped = self.stereo("swapped.wav", (659, 440))
        with self.assertRaisesRegex(ValueError, "expected 440 Hz test tone"):
            compare(ref, swapped, 2, self.frames, strict=False, tone_order=True)

    def test_arbitrary_dual_mono_order_with_official_pcm_tolerance(self):
        ref = self.stereo("ref.wav", (311, 733))
        lower_gain = self.stereo("reference.wav", (311, 733), amp=4000)
        compare(ref, lower_gain, 2, self.frames, strict=False)
        swapped = self.stereo("swapped.wav", (733, 311))
        with self.assertRaisesRegex(ValueError, "channel order"):
            compare(ref, swapped, 2, self.frames, strict=False)

    def runtest(self, engine, log, *, fast=False):
        args = SimpleNamespace(ng=self.folder / "ng", models=self.folder, gpu="test device", timeout=61)
        dest = self.folder / "fallback.tsac"
        dest.write_bytes(b"codec output")
        proc = subprocess.CompletedProcess([], 0, stdout=log)
        with patch("validate_local.subprocess.run", return_value=proc) as fake:
            run(args, engine, "c", self.folder / "source.wav", dest, fast, 6, 1, BLOCK)
        return fake.call_args[0][0]

    def test_logs_ignore_paths_but_reject_fallback_and_old_retry(self):
        text = b"c: /temp/source.wav -> /temp/fallback.tsac\n[trf_enc] CPU frames=1\n"
        self.runtest("cpu", text)
        for warning in (
            b"Invalid CRC32",
            b"Warning: Vulkan init failed, falling back to CPU",
            b"tsac-ng: retrying legacy Vulkan Transformer after CPU CRC mismatch",
            b"tsac-ng: Vulkan Transformer encode unavailable (code -10), falling back to CPU Transformer",
        ):
            with self.subTest(warning=warning):
                with self.assertRaisesRegex(ValueError, "CRC, retry or fallback"):
                    self.runtest("cpu", text + warning + b"\n")

    def test_stable_and_opt_in_entropy_logs_are_separate(self):
        gpu = b"[vk] GPU: test device\n[vk_enc] frames=1\n"
        cpu_trf = b"[trf_enc] CPU frames=1\n"
        vk_trf = b"[vk_trf_enc] frames=1\n"
        vk_cmd = self.runtest("vk", gpu + cpu_trf)
        self.assertIn("--vulkan", vk_cmd)
        self.assertIn("--no-vulkan-transformer", vk_cmd)
        vk_trf_cmd = self.runtest("vk-trf", gpu + vk_trf)
        self.assertIn("--vulkan", vk_trf_cmd)
        self.assertNotIn("--no-vulkan-transformer", vk_trf_cmd)
        self.assertIn("-f", self.runtest("vk-trf", gpu, fast=True))
        for engine, wrong_log, fast in (("vk", vk_trf, False), ("vk-trf", cpu_trf, False),
                                        ("vk-trf", vk_trf, True)):
            with self.subTest(engine=engine, fast=fast):
                with self.assertRaisesRegex(ValueError, "unexpected entropy path"):
                    self.runtest(engine, gpu + wrong_log, fast=fast)

    def test_timeout_persists_partial_output(self):
        args = SimpleNamespace(ng=self.folder / "ng", models=self.folder, timeout=123)
        dest = self.folder / "target.tsac"
        err = subprocess.TimeoutExpired(["ng"], args.timeout, output=b"started")
        with patch("validate_local.subprocess.run", side_effect=err) as fake:
            with self.assertRaisesRegex(ValueError, "timeout after 123s"):
                run(args, "cpu", "c", self.folder / "source.wav", dest, False, 6, 1, BLOCK)
        self.assertEqual(fake.call_args.kwargs["timeout"], 123)
        self.assertIn(b"started\n[validator] timed out after 123s", dest.with_suffix(".tsac.log").read_bytes())

    def test_normal_header_at_multistream_boundary(self):
        for engine, blocks, streams in (("vk-trf", 1024, 1), ("vk-trf", 1025, 2),
                                        ("vk", 1025, 1), ("cpu", 1025, 1)):
            with self.subTest(engine=engine, blocks=blocks):
                stream = self.folder / f"{engine}-2ch.tsac"
                prefix = b"FBAZ\x00\x01\x81\x06"
                stream.write_bytes(prefix + struct.pack(">IH", blocks, streams))
                check_stream_header(stream, "local", False, 2, 6, blocks)
                stream.write_bytes(prefix + struct.pack(">IH", blocks, 3))
                with self.assertRaisesRegex(ValueError, "Normal entropy stream"):
                    check_stream_header(stream, "local", False, 2, 6, blocks)
        stream = self.folder / "vk-trf-2ch.tsac"
        stream.write_bytes(prefix + struct.pack(">IH", 1025, 1))
        check_stream_header(stream, "local", False, 2, 6, 1025)
        with self.assertRaisesRegex(ValueError, "expected 2 Normal"):
            check_stream_header(stream, "local", False, 2, 6, 1025, require_vk_streams=2)


if __name__ == "__main__":
    unittest.main()
