#!/usr/bin/env python3
"""Offline TSAC interop check on generated WAVs. See docs/LOCAL_VALIDATION.md."""

import argparse
import hashlib
import math
from pathlib import Path
import struct
import subprocess
import time
import wave


RATE = 44100
BLOCK = 512
TONE_HZ = (440, 659)
# Match diagnostic lines, not filenames printed by verbose mode.
REJECTED_DIAGNOSTICS = (
    "invalid crc32", "error: invalid crc32", "error: crc mismatch;",
    "tsac-ng: normal-mode crc32 mismatch", "warning: vulkan init failed, falling back to cpu",
    "tsac-ng: retrying legacy vulkan transformer", "tsac-ng: vulkan transformer crc mismatch",
    "tsac-ng: vulkan transformer encode unavailable", "tsac-ng: vulkan transformer decode unavailable",
)
CPU_TRF = ("[trf_enc]", "[trf_dec]")
VK_TRF = ("[vk_trf_enc]", "[vk_trf_dec]")
GPU_ENGINES = ("vk", "vk-trf")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def check_models(folder, mono_only):
    manifest = Path(__file__).resolve().with_name("models.sha256")
    for row in manifest.read_text().splitlines():
        digest, name = row.split()
        if mono_only and "stereo" in name:
            continue
        sha = hashlib.sha256()
        with (folder / name).open("rb") as model:
            for chunk in iter(lambda: model.read(2**20), b""):
                sha.update(chunk)
        check(sha.hexdigest() == digest, f"{name}: unexpected SHA-256")


def tone(path, channels, frames):
    # Block-aligned files avoid mistaking end padding for a decoder difference.
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, 2, RATE, frames, "NONE", "not compressed"))
        for start in range(0, frames, BLOCK):
            pcm = [round(9000 * math.sin(2 * math.pi * freq * i / RATE))
                   for i in range(start, start + BLOCK) for freq in TONE_HZ[:channels]]
            wav.writeframesraw(struct.pack(f"<{len(pcm)}h", *pcm))


def check_tone_order(path, energy, s1, s2, coeff, frames):
    # Goertzel power at the two test frequencies, independent of phase and gain.
    for ch in range(2):
        power = [s1[ch][i]**2 + s2[ch][i]**2 - coeff[i] * s1[ch][i] * s2[ch][i]
                 for i in range(2)]
        check(power[ch] > max(1.5 * power[1 - ch], 0.05 * energy[ch] * frames),
              f"{path}: channel {ch + 1} does not carry its expected {TONE_HZ[ch]} Hz test tone")


def samples(path, channels, frames, tone_order=False):
    # Only the PCM16 and float32 WAV outputs of the two local decoders.
    with path.open("rb") as wav:
        header = wav.read(12)
        check(header[:4] == b"RIFF" and header[8:] == b"WAVE", f"{path}: not WAV")
        fmt = None
        while True:
            chunk, size = struct.unpack("<4sI", wav.read(8))
            if chunk == b"data":
                break
            if chunk == b"fmt ":
                check(size >= 16, f"{path}: short fmt")
                fmt = struct.unpack("<HHIIHH", wav.read(16))
                size -= 16
            wav.seek(size + size % 2, 1)
        check(fmt and fmt[1:3] == (channels, RATE), f"{path}: wrong channels or rate")
        encoding = (fmt[0], fmt[-1])
        check(encoding in ((1, 16), (3, 32)), f"{path}: unsupported WAV {encoding}")
        width = fmt[-1] // 8
        check(size == channels * frames * width, f"{path}: unexpected sample count")
        rms = [0.0] * channels
        separation = 0.0
        if tone_order:
            coeff = [2 * math.cos(2 * math.pi * hz / RATE) for hz in TONE_HZ]
            s1, s2 = [[0.0, 0.0] for _ in range(2)], [[0.0, 0.0] for _ in range(2)]
        for _ in range(frames // BLOCK):
            block = struct.unpack(f"<{channels * BLOCK}{'h' if width == 2 else 'f'}",
                                  wav.read(channels * BLOCK * width))
            for index, value in enumerate(block):
                if width == 2:
                    value /= 32768
                check(math.isfinite(value), "non-finite PCM")
                ch = index % channels
                rms[ch] += value * value
                if tone_order:
                    for i, c in enumerate(coeff):
                        s1[ch][i], s2[ch][i] = value + c * s1[ch][i] - s2[ch][i], s1[ch][i]
                if ch == 0:
                    left = value
                else:
                    separation += (left - value) ** 2
                yield value
        check(channels == 1 or separation > frames * 1e-8, f"{path}: indistinguishable channels")
        check(min(rms) > frames * 1e-8, f"{path}: near-silent channel")
        if tone_order:
            check_tone_order(path, rms, s1, s2, coeff, frames)


def compare(ref, test, channels, frames, strict=True, tone_order=False):
    peak = total = lr_dot = lr_ref = lr_test = 0.0
    # Exhaust both generators so both sets of channel checks run.
    left = samples(ref, channels, frames, tone_order)
    right = samples(test, channels, frames, tone_order)
    for i in range(channels * frames):
        a, b = next(left), next(right)
        diff = abs(a - b)
        peak = max(peak, diff)
        total += diff * diff
        if channels == 2 and not strict and not tone_order:
            if i % 2:
                da, db = a_l - a, b_l - b
                lr_dot += da * db
                lr_ref += da * da
                lr_test += db * db
            else:
                a_l, b_l = a, b
    check(next(left, None) is None and next(right, None) is None, "extra PCM")
    if channels == 2 and not strict and not tone_order:
        # For an existing dual-mono sample (unknown tones), only certify order
        # when the L-R signal agrees better in-place than after swapping L/R.
        lr_corr = lr_dot / math.sqrt(lr_ref * lr_test)
        check(lr_corr > 0.1, f"{test}: channel order swaps or cannot be verified against {ref}")
    rmse = math.sqrt(total / (channels * frames))
    if strict:
        print(f"{test.name}: same-stream RMSE={rmse:.6g}, max={peak:.6g}", flush=True)
        check(rmse <= 0.001 and peak <= 0.01, f"{test.name}: review PCM differences")
    else:
        print(f"{test.name}: official-ref PCM diff (info only) RMSE={rmse:.6g}, max={peak:.6g}",
              flush=True)
    return rmse, peak


def run(args, engine, action, source, dest, fast, quality, model_channels, frames):
    official = engine == "bellard"
    exe = args.bellard if official else args.ng
    flags = ["-v"]
    if official and args.bellard_cuda:
        flags += ["--cuda"]
    if not official:
        suffix = "mono_q8.bin" if model_channels == 1 else "stereo_q8.bin"
        flags += ["-m", str(args.models / ("dac_" + suffix))]
        if not fast:
            flags += ["-M", str(args.models / ("tsac_" + suffix))]
        if engine == "vk":
            flags += ["--vulkan", "--no-vulkan-transformer"]
        elif engine == "vk-trf":
            flags += ["--vulkan"]
    if action == "c":
        flags += ["-q", str(quality)]
        if fast:
            flags += ["-f"]
    cmd = [str(exe), *flags, action, str(source), str(dest)]
    log = dest.with_name(dest.name + ".log")
    start = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=exe.parent, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=args.timeout)
    except subprocess.TimeoutExpired as e:
        log.write_bytes((e.output or b"") + f"\n[validator] timed out after {args.timeout}s\n".encode())
        raise ValueError(f"{dest.name}: timeout after {args.timeout}s, see {log}") from None
    elapsed = time.perf_counter() - start
    log.write_bytes(proc.stdout)
    lines = [line.strip().lower() for line in proc.stdout.decode(errors="replace").splitlines()]
    print(f"{dest.name}: {elapsed:.3f}s, {frames / RATE / elapsed:.2f}x realtime",
          flush=True)
    check(proc.returncode == 0 and dest.is_file() and dest.stat().st_size,
          f"{dest.name}: exit {proc.returncode}, see {log}")
    check(not any(line.startswith(REJECTED_DIAGNOSTICS) for line in lines),
          f"{dest.name}: CRC, retry or fallback diagnostic, see {log}")
    if engine in GPU_ENGINES:
        gpu = [line[len("[vk] gpu:"):].strip() for line in lines if line.startswith("[vk] gpu:")]
        check(any(args.gpu.lower() in name for name in gpu), f"wrong Vulkan device: {gpu}")
        marker = "[vk_enc]" if action == "c" else "[vk_dac]"
        check(any(line.startswith(marker) for line in lines), f"{dest.name}: missing {marker}, see {log}")
    if not official:
        expected = () if fast else ((VK_TRF if engine == "vk-trf" else CPU_TRF)[action == "d"],)
        found = {mark for mark in CPU_TRF + VK_TRF for line in lines if line.startswith(mark)}
        check(found == set(expected), f"{dest.name}: unexpected entropy path {found}, see {log}")


def decode_matrix(args, engines, stream, origin, fast, quality, channels, frames,
                  official_diffs, dual=False):
    tone_order = channels == 2 and not dual
    ref = None
    ref_engine = None
    for dec in engines:
        wav = args.out / f"{origin}-{stream.name}-{dec}.wav"
        run(args, dec, "d", stream, wav, fast, quality, 1 if dual else channels, frames)
        if ref is None:
            ref = wav
            ref_engine = dec
            if len(engines) == 1:
                for _ in samples(ref, channels, frames, tone_order):
                    pass
        else:
            strict = (ref_engine != "bellard" and dec != "bellard")
            rmse, peak = compare(ref, wav, channels, frames, strict=strict, tone_order=tone_order)
            if not strict:
                mode = "Dual-Fast" if dual else ("Fast" if fast else "Normal")
                official_diffs.append((wav.name, mode, channels, rmse, peak))


def check_stream_header(stream, origin, fast, channels, quality, blocks, require_vk_streams=None):
    with stream.open("rb") as f:
        header = f.read(8 if fast else 14)
    check(header[:8] == b"FBAZ" + bytes([0, int(not fast), 1 + 128 * (channels - 1), quality]),
          f"{stream}: unexpected mode, channels or codebooks")
    if not fast:
        check(len(header) == 14, f"{stream}: short Normal header")
        frames, streams = struct.unpack(">IH", header[8:])
        check(frames == blocks and streams > 0, f"{stream}: unexpected Normal frame or stream count")
        if origin == "local" and stream.name.startswith("vk-trf-"):
            limit = min(128, (blocks + 1023) // 1024)
            check(streams <= limit, f"{stream}: expected at most {limit} Normal entropy stream(s), got {streams}")
            if require_vk_streams is not None:
                check(streams == require_vk_streams,
                      f"{stream}: expected {require_vk_streams} Normal entropy stream(s), got {streams}")
        elif origin == "local" and stream.name.startswith(("cpu-", "vk-")):
            check(streams == 1, f"{stream}: expected 1 Normal entropy stream, got {streams}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ng", type=Path, required=True, help="local tsac-ng binary")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory, never overwritten")
    parser.add_argument("--gpu", help="also require Vulkan DAC on a device matching this substring")
    parser.add_argument("--vulkan-transformer", action="store_true",
                        help="require the experimental GPU Transformer path instead of stable Vulkan DAC + CPU Transformer")
    parser.add_argument("--require-vulkan-streams", type=int, metavar="COUNT",
                        help="require this exact Normal stream count for experimental local encodes")
    parser.add_argument("--timeout", type=int, default=1800, metavar="SECONDS",
                        help="per-command timeout in seconds (default: %(default)s)")
    parser.add_argument("--bellard", type=Path, help="also use a local official tsac executable")
    parser.add_argument("--bellard-cuda", action="store_true", help="NVIDIA only: official tsac --cuda")
    parser.add_argument("--max-quality", action="store_true", help="use 9/12 codebooks instead of 6")
    parser.add_argument("--peer", type=Path, help="other host's trusted results directory")
    parser.add_argument("--dual-fast", type=Path, help="trusted separate-channel v0 with distinct L/R")
    parser.add_argument("--mono-only", action="store_true")
    parser.add_argument("--blocks", type=int, default=48)
    args = parser.parse_args()
    check(not args.bellard_cuda or args.bellard, "--bellard-cuda requires --bellard")
    check(not args.vulkan_transformer or args.gpu, "--vulkan-transformer requires --gpu")
    check(args.timeout > 0, "--timeout must be positive")
    check(1 <= args.blocks <= 4096, "Use 1 to 4096 blocks")
    if args.require_vulkan_streams is not None:
        check(args.vulkan_transformer, "--require-vulkan-streams requires --vulkan-transformer")
        check(1 <= args.require_vulkan_streams <= min(128, (args.blocks + 1023) // 1024),
              "requested Vulkan stream count exceeds the range for --blocks")
    for key in ("ng", "models", "bellard", "peer", "dual_fast"):
        path = getattr(args, key)
        if path is not None:
            setattr(args, key, path.resolve(strict=True))
    check_models(args.models, args.mono_only)
    args.out = out = args.out.resolve()
    out.mkdir(parents=True)
    vk_engine = "vk-trf" if args.vulkan_transformer else "vk"
    engines = ["cpu"] + ([vk_engine] if args.gpu else []) + (["bellard"] if args.bellard else [])
    print("Testing:", engines, "blocks:", args.blocks, "peer:", bool(args.peer), flush=True)
    frames = args.blocks * BLOCK
    official_diffs = []
    for channels in ([1] if args.mono_only else [1, 2]):
        source = out / f"tone-{channels}ch.wav"
        tone(source, channels, frames)
        quality = (9 if channels == 1 else 12) if args.max_quality else 6
        for fast in (False, True):
            ext = "txc" if fast else "tsac"
            streams = []
            for enc in engines:
                stream = out / f"{enc}-{channels}ch.{ext}"
                run(args, enc, "c", source, stream, fast, quality, channels, frames)
                streams.append(("local", stream))
            if args.peer:
                peer_found = 0
                for enc in ("cpu", vk_engine, "bellard"):
                    peer = args.peer / f"{enc}-{channels}ch.{ext}"
                    if peer.exists():
                        streams.append(("peer", peer))
                        peer_found += 1
                    elif enc != "bellard":
                        print(f"peer missing (skipped, untested): {peer.name}", flush=True)
                check(peer_found > 0,
                      f"{args.peer}: no peer streams found for {channels}ch .{ext}")
            for origin, stream in streams:
                check_stream_header(stream, origin, fast, channels, quality, args.blocks,
                                    args.require_vulkan_streams)
                decode_matrix(args, engines, stream, origin, fast, quality, channels, frames,
                              official_diffs)
    if args.dual_fast:
        stream = args.dual_fast
        with stream.open("rb") as f:
            header = f.read(8)
        check(len(header) == 8 and header[:7] == b"FBAZ\x00\x00\x02" and 1 <= header[7] <= 9,
              "expected a separate-channel v0 file using two mono streams")
        blocks, padding = divmod((stream.stat().st_size - 8) * 8, 2 * 10 * header[7])
        check(0 < blocks <= 4096 and padding < 8, "expected a short, block-complete dual v0")
        decode_matrix(args, engines, stream, "dual", True, header[7], 2, blocks * BLOCK,
                      official_diffs, dual=True)
    if official_diffs:
        print("Official cross-implementation PCM differences "
              "(reported separately; gated on exit/CRC/channels/frames/L-R):", flush=True)
        for name, mode, ch, rmse, peak in official_diffs:
            print(f"  {name} ({mode}, {ch}ch): RMSE={rmse:.6g}, max={peak:.6g}", flush=True)
    print("PASS:", engines, "(only the configurations listed above)", flush=True)


if __name__ == "__main__":
    main()
