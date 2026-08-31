"""Fetch the official Kornia LoFTR outdoor checkpoint during Docker build."""
from __future__ import annotations

import argparse
from pathlib import Path

import httpx

CHECKPOINT_URL = "https://huggingface.co/kornia/loftr/resolve/main/loftr_outdoor.ckpt"
MIN_EXPECTED_BYTES = 10_000_000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    destination = Path(args.destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with httpx.stream("GET", CHECKPOINT_URL, follow_redirects=True, timeout=120) as response:
        response.raise_for_status()
        with destination.open("wb") as file:
            for chunk in response.iter_bytes():
                file.write(chunk)

    if destination.stat().st_size < MIN_EXPECTED_BYTES:
        destination.unlink(missing_ok=True)
        raise RuntimeError("Downloaded LoFTR checkpoint is unexpectedly small")
    print(f"LoFTR checkpoint saved to {destination} ({destination.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
