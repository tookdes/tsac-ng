# Troubleshooting

## A fresh build cannot find models

From the repository root run `sh scripts/download_models.sh ./models/tsac`.
Pass `-m ./models/tsac` explicitly, especially when running from a different
working directory. If you only have the DAC model, use fast mode for encoding;
a normal stream also needs the matching Transformer.

The downloader must exit zero and confirm all four digests. If a mirror
returns an error or text instead of model bytes, the script retries the
other source and rejects bad content. An old file is not proof of success.
Verify manually against [the pinned manifest](../scripts/models.sha256)
or download the [release files](https://github.com/Hope2333/tsac-ng/releases/expanded_assets/v0.1.0-models).

## A command fails or chooses an unexpected path

- Place options before `c`, `d` or `t`. Use `-h` to inspect this build's
  interface, not the reference executable's.
- Use 44,100 Hz mono or stereo PCM WAV input. Convert compressed audio or
  other sample rates first. There is no implicit FFmpeg conversion.
- For GPU work, use [Vulkan](GPU_BACKENDS.md); verify the actual device and
  DAC log lines. For an experimental Transformer test, verify its own GPU
  markers and absence of fallback too. A successful CPU fallback is not a
  GPU test pass.
- Use different filenames for input and output. Check available space and
  the RIFF size limit before decoding long recordings.

## A decoded file differs from the original

This is a lossy codec. Compare decoders on the **same bitstream**, with the
same model pair. Check rate, channels, total frames, per-channel RMS and
maximum error over the full output; the last block may be padded. A normal
decode cannot succeed without verifying the index CRC. Check the model
digests, software version and backend. A legacy GPU-written Normal file may
need a Vulkan retry; some experimental streams may work only on the
encoding driver. If portability matters, re-encode from the original with
the stable backend rather than from a lossy decode. Fast streams have no
CRC. Do not discard the original or treat a partial output as valid.

For a report, include the commit, build options, device and driver, full CLI
arguments with private paths removed, exit codes and the relevant log lines.
Use generated samples rather than private recordings when reproducing issues.
