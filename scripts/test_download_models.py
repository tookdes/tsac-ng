"""Offline tests: expose only core file tools and a mock downloader on PATH."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
MODELS = ("dac_mono_q8.bin", "dac_stereo_q8.bin", "tsac_mono_q8.bin", "tsac_stereo_q8.bin")

MOCK_FETCH = r"""#!/bin/sh
case $0 in
    */curl) case " $* " in *" -fsSL "*) ;; *) exit 64 ;; esac ;;
esac
while [ "$#" -gt 0 ]; do
    case $1 in
        -o|-O) dest=$2; shift ;;
        https://*) url=$1 ;;
    esac
    shift
done
echo "$url" >> "$LOG"
name=${url##*/}
name=${name%%\?*}
case "$MODE:$url" in
    error:*|partial:https://github.com/*) printf partial > "$dest"; exit 6 ;;
    html:*|corrupt:https://github.com/*) printf '<html>error</html>' > "$dest"; exit 0 ;;
    empty:*) : > "$dest"; exit 0 ;;
esac
printf 'mock:%s' "$name" > "$dest"
"""


@unittest.skipIf(os.name != "posix", "the downloader uses /bin/sh")
class DownloadTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(prefix="tsac models ")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.out = self.root / "out dir"
        self.out.mkdir()
        self.log = self.root / "calls"
        self.script = self.root / "download_models.sh"
        shutil.copy(HERE / self.script.name, self.script)
        self.files = {name: ("mock:" + name).encode() for name in MODELS}
        self.manifest = self.root / "models.sha256"
        self.manifest.write_text("".join(
            f"{hashlib.sha256(data).hexdigest()}  {name}\n"
            for name, data in self.files.items()
        ))
        self.tools = self.root / "bin"
        self.tools.mkdir()
        for tool in ("awk", "dirname", "mkdir", "mv", "rm", "chmod", "mktemp",
                     "sha256sum" if shutil.which("sha256sum") else "shasum"):
            target = shutil.which(tool)
            self.assertTrue(target, tool)
            (self.tools / tool).symlink_to(target)

    def download(self, tool, mode, success=True):
        exe = self.tools / tool
        exe.write_text(MOCK_FETCH)
        exe.chmod(0o755)
        self.log.write_text("")
        proc = subprocess.run(
            ["/bin/sh", str(self.script), str(self.out)],
            env=dict(os.environ, PATH=str(self.tools), MODE=mode, LOG=str(self.log)),
            capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(proc.returncode == 0, success, proc.stdout + proc.stderr)
        self.assertFalse(list(self.out.glob(".*")), "temporary file leaked")
        if success:
            self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()}, self.files)
        return self.log.read_text().splitlines()

    def test_release_manifest(self):
        lines = (HERE / "models.sha256").read_text().splitlines()
        self.assertEqual([line.split()[1] for line in lines], list(MODELS))
        for line in lines:
            self.assertRegex(line, r"^[0-9a-f]{64}  \S+$")

    def test_curl_cache_and_repair(self):
        calls = self.download("curl", "ok")
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(url.startswith("https://github.com/") for url in calls))
        self.assertEqual(self.download("curl", "error"), [])
        (self.out / MODELS[0]).write_bytes(b"")
        (self.out / MODELS[2]).write_bytes(b"not a model")
        self.assertEqual(len(self.download("curl", "ok")), 2)

    def test_wget_partial_uses_fresh_file_on_retry(self):
        calls = self.download("wget", "partial")
        self.assertEqual(len(calls), 8)
        self.assertTrue(all(url.startswith("https://huggingface.co/") for url in calls[1::2]))

    def test_wrong_digest_retries(self):
        self.assertEqual(len(self.download("curl", "corrupt")), 8)

    def test_failure_preserves_existing_files(self):
        old = self.out / MODELS[0]
        old.write_bytes(b"previous")
        for mode in ("error", "empty", "html"):
            with self.subTest(mode=mode):
                self.assertEqual(len(self.download("wget", mode, success=False)), 8)
                self.assertEqual(list(self.out.iterdir()), [old])
                self.assertEqual(old.read_bytes(), b"previous")


if __name__ == "__main__":
    unittest.main()
