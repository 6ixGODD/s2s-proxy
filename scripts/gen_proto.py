#!/usr/bin/env python
"""Regenerate protobuf Python bindings from s2s_server/proto/s2s.proto.

Run from the project root::

    python scripts/gen_proto.py

Requires grpcio-tools and mypy-protobuf (both in the ``server`` dependency
group)::

    uv sync --group server

Output files written to ``s2s_server/proto/``::

    s2s_pb2.py   — runtime bindings
    s2s_pb2.pyi  — mypy type stubs (via mypy-protobuf)
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).parent.parent
PROTO_DIR = PROJECT_ROOT / "s2s_server" / "proto"
PROTO_FILE = PROTO_DIR / "s2s.proto"


def main() -> None:
    if not PROTO_FILE.exists():
        print(f"❌  Proto file not found: {PROTO_FILE}", file=sys.stderr)
        sys.exit(1)

    cmd = [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
        f"--proto_path={PROTO_DIR}",
        f"--python_out={PROTO_DIR}",
        f"--mypy_out={PROTO_DIR}",
        str(PROTO_FILE),
    ]

    print(f"→  {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print("❌  protoc failed:", file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        sys.exit(result.returncode)

    print("✅  Generated:")
    for f in sorted(PROTO_DIR.glob("s2s_pb2*")):
        print(f"   {f.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
