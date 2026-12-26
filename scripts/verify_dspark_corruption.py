#!/usr/bin/env python3
"""Verify whether inclusionAI/Ling-3.3-flash-dspark/draft_model.safetensors
still has zeroed 4KB pages directly against Hugging Face CDN via HTTP Range requests.

No full download required (~200 KB transferred total).
"""
import json
import struct
import subprocess

URL = "https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark/resolve/209b980dcb8f20f130dabf04f279fdb4ecfe6f0c/draft_model.safetensors"


def fetch_range(start: int, end: int) -> bytes:
    return subprocess.check_output(
        ["curl", "-fsSL", "-r", f"{start}-{end}", URL], timeout=30
    )


def main() -> None:
    hdr_len = struct.unpack("<Q", fetch_range(0, 7))[0]
    data_start = 8 + hdr_len
    hdr = json.loads(fetch_range(8, data_start - 1).decode("utf-8"))
    print(f"Header length: {hdr_len} bytes (data_start={data_start})")

    norms = [
        k for k in sorted(hdr.keys())
        if k != "__metadata__" and ("layernorm" in k or "norm.weight" in k)
    ]
    any_corrupt = False
    for k in norms:
        meta = hdr[k]
        off0, off1 = meta["data_offsets"]
        abs0, abs1 = data_start + off0, data_start + off1 - 1
        raw = fetch_range(abs0, abs1)
        n_el = len(raw) // 2
        zeros = sum(1 for i in range(0, len(raw), 2) if raw[i] == 0 and raw[i + 1] == 0)
        pct = 100.0 * zeros / max(1, n_el)
        if zeros > 0:
            any_corrupt = True
        print(f"  {k:52s} | {meta['dtype']} {str(meta['shape']):8s} | zeros={zeros:4d}/{n_el:4d} ({pct:5.1f}%)")

    print("\nSTATUS:", "CORRUPTED (zeroed layernorms present)" if any_corrupt else "CLEAN (all layernorms non-zero!)")


if __name__ == "__main__":
    main()
