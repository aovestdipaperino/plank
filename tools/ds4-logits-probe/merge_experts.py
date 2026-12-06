#!/usr/bin/env python3
"""Copy the C's per-layer expert choices from probe dumps into the logits fixture.

Usage: merge_experts.py <probe-out-dir> <logits_oracle.json>

The dumps are run.sh's c-<case>-<pos>.bin, one per position of every fixture
case (case numbers follow the fixture's order). Each position's logits in the
dump must equal the fixture's recorded top-64 bit for bit, which proves the
probe ran the same graph as record_logits_oracle; the script refuses
otherwise.
"""

import json
import struct
import sys

E = 5120
H = 4 * E
LAYERS = 40
# Floats per layer: block_attn, after_attn, ffn_norm, block_moe, residual,
# selected (6 x i32), weights (6), qr, kv, latent, heads, low.
PER = E * 3 + H * 2 + 12 + 1280 + 512 + 512 + 32768 + 8192
SELECTED = E * 3 + H * 2


def main():
    out_dir, fixture_path = sys.argv[1], sys.argv[2]
    with open(fixture_path) as f:
        fixture = json.load(f)
    for ci, case in enumerate(fixture["cases"]):
        for pos, want in enumerate(case["positions"]):
            with open(f"{out_dir}/c-{ci}-{pos}.bin", "rb") as f:
                blob = f.read()
            logits = LAYERS * PER * 4
            for token, bits in want["top"]:
                (got,) = struct.unpack_from("<I", blob, logits + token * 4)
                if got != bits:
                    sys.exit(f"case {ci} pos {pos}: logit {token} differs from the fixture")
            want["experts"] = [
                list(struct.unpack_from("<6i", blob, (il * PER + SELECTED) * 4))
                for il in range(LAYERS)
            ]
    with open(fixture_path, "w") as f:
        json.dump(fixture, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
