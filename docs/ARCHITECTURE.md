# tsac-ng architecture

The command-line front end calls the same codec API as library users.
`src/tsac_codec.c` and its included files handle model selection, backend
routing and WAV I/O. A DAC model maps between PCM and a sequence of residual
vector quantizer indices. Normal mode also needs the corresponding
Transformer; fast mode packs indices directly. The decoder reconstructs a
lossy waveform, not the exact original samples.

## FBAZ byte layout used by this implementation

Integers in the header are big-endian. The version, not the filename
extension, selects the mode. See `src/txc_format.c` for the reader and writer.

| Byte offset | Length | Meaning |
|---|---:|---|
| 0 | 4 | ASCII `FBAZ` |
| 4 | 2 | Version: 0 fast, 1 normal |
| 6 | 1 | Bit 7: mono (0) or joint stereo (1) model. Bits 0–6: channel stream count. |
| 7 | 1 | Number of codebooks: 1–9 mono, 1–12 joint stereo |

This CLI encodes a single channel stream: the flags are `0x01` for mono and
`0x81` for joint stereo. A channel stream is not a parallel entropy stream.
The sample rate is fixed at 44,100 Hz; one block corresponds to **512 samples
per channel**. The container does not store the input's exact final partial
block length, so round-trip output can include padding.

### Fast (v0)

The payload begins at byte 8. Each index uses 10 bits, most significant bit
first. The final byte can contain unused low bits. No Transformer, explicit
frame count or trailing CRC is present. A successful fast decode is not an
integrity test.

### Normal (v1)

| Byte offset | Length | Meaning |
|---|---:|---|
| 8 | 4 | Number of blocks |
| 12 | 2 | Parallel entropy streams |
| 14 | variable | Range-coded payload |
| Last 4 bytes | 4 | Big-endian CRC32 of the decoded indices |

The CRC input is the index sequence represented as little-endian 32-bit
integers (polynomial `0x04C11DB7`, initial value `0xFFFFFFFF`). It is not
a checksum of the output WAV or a measure of the DAC's numerical accuracy.

## Memory

The file API is not a streaming API. Estimate the decoded PCM allocation as
`blocks × 512 × output_channels × sizeof(float)`. The compressed input,
index buffers, model weights, workspaces and any GPU allocations are extra.
Measure peak process memory and device memory separately.

## References

- [API](API.md), [CPU and Vulkan](GPU_BACKENDS.md), [model provenance](../THIRD_PARTY.md).
- The old round reports and BF8 investigation describe experiments, not a format specification.
