# Sources and notices

**tsac-ng** is an independent, AI-assisted reimplementation of the audio
codec, based on [Hope2333/tsac-ng](https://github.com/Hope2333/tsac-ng).
See [LICENSE](LICENSE) for the project's MIT notice.

**TSAC and libnc.** The reference implementation is
[Fabrice Bellard's TSAC](https://bellard.org/tsac/). Development included
observing its outputs, debugging and binary analysis. The Git history
contains research notes and disassembly excerpts from libnc. These are not
inputs to the codec build. The research directories are excluded from
`git archive`; they remain visible in a clone. No separation of the analysis
and implementation teams is asserted.

Bellard's [TSAC readme, §3](https://bellard.org/tsac/readme.txt) gives this
notice for the reference software:

> Copyright (c) 2023-2024 Fabrice Bellard

The MIT permission notice, condition and warranty disclaimer reproduced in
[LICENSE](LICENSE) apply to that notice as well. Retain both notices when
distributing these materials.

**Weights.** TSAC uses a modified Descript Audio Codec and a Transformer.
The build does not include or download model weights. The optional downloader
uses the four SHA-256 values in `scripts/models.sha256`, recorded from the
[Hope2333 v0.1.0-models release assets](https://github.com/Hope2333/tsac-ng/releases/expanded_assets/v0.1.0-models).
It tries that release first, then the legacy Hugging Face mirror, checking the
same digest either way. The mirror may require access or be unavailable.

Both mono file digests were also checked against the Windows archive linked
from Bellard's download page (2024-05-08). That check does not cover stereo
files, other versions or other sources. A digest identifies the bytes, not
the terms under which a model may be redistributed. Consult the source package
and preserve applicable notices before bundling models or reference binaries;
the tsac-ng license does not relicense them.
