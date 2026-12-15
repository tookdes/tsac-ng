#!/usr/bin/env python3
"""Compile Vulkan GLSL compute shaders (.comp) to SPIR-V and generate C headers."""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHADER_DIR = os.path.join(ROOT, "src", "vulkan", "shaders")

DAC_SHADERS = ["conv1d", "convt1d", "snake", "add"]
TRF_SHADERS = [
    "trf_accum_cb",
    "trf_layernorm",
    "trf_quant_bf8l",
    "trf_mm_bf8l",
    "trf_rope_kv",
    "trf_attn",
    "trf_elem",
    "trf_softmax",
]


def find_glslc() -> str:
    env_bin = os.environ.get("GLSLC")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    found = shutil.which("glslc")
    if found:
        return found
    raise FileNotFoundError("glslc not found in PATH (set GLSLC env var to glslc executable)")


def compile_shader(glslc: str, name: str, tmpdir: str) -> bytes:
    src = os.path.join(SHADER_DIR, f"{name}.comp")
    dst = os.path.join(tmpdir, f"{name}.spv")
    subprocess.run([glslc, "-O", src, "-o", dst], check=True)
    with open(dst, "rb") as f:
        return f.read()


def fmt_c_array(name: str, data: bytes, include_len: bool = False) -> str:
    rows = [
        "    " + ", ".join(f"0x{b:02x}" for b in data[i : i + 16])
        for i in range(0, len(data), 16)
    ]
    out = f"static const uint8_t spv_{name}[] = {{\n" + ",\n".join(rows) + "\n};\n"
    if include_len:
        out += f"static const size_t spv_{name}_len = sizeof(spv_{name});\n"
    return out


def main() -> int:
    glslc = find_glslc()
    with tempfile.TemporaryDirectory() as tmpdir:
        dac_out = [
            "/* Auto-generated SPIR-V headers (scripts/compile_vk_shaders.py) */",
            "#ifndef VULKAN_SHADERS_H",
            "#define VULKAN_SHADERS_H",
            "#include <stdint.h>",
            "#include <stddef.h>\n",
        ]
        entries = []
        for name in DAC_SHADERS:
            data = compile_shader(glslc, name, tmpdir)
            dac_out.append(fmt_c_array(name, data, include_len=False))
            entries.append((name, len(data)))
        dac_out.append("typedef struct { const char *name; const uint8_t *code; size_t len; } VkShaderEntry;")
        dac_out.append("static const VkShaderEntry shader_table[] = {")
        for name, length in entries:
            dac_out.append(f'    {{ "{name}", spv_{name}, {length} }},')
        dac_out.append("};")
        dac_out.append(f"static const int shader_table_count = {len(entries)};")
        dac_out.append("#endif\n")
        with open(os.path.join(ROOT, "src", "vulkan", "vulkan_shaders.h"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(dac_out))

        trf_out = [
            "/* Auto-generated SPIR-V headers for Vulkan Transformer shaders (scripts/compile_vk_shaders.py) */",
            "#ifndef VULKAN_TRF_SHADERS_H",
            "#define VULKAN_TRF_SHADERS_H",
            "#include <stdint.h>",
            "#include <stddef.h>\n",
        ]
        for name in TRF_SHADERS:
            data = compile_shader(glslc, name, tmpdir)
            trf_out.append(fmt_c_array(name, data, include_len=True))
        trf_out.append("#endif\n")
        with open(os.path.join(ROOT, "src", "vulkan", "vulkan_trf_shaders.h"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(trf_out))

    print(f"Compiled {len(DAC_SHADERS)} DAC + {len(TRF_SHADERS)} Transformer shaders successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
