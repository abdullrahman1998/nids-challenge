"""Resumable download of the CSE-CIC-IDS2018 ML CSVs from the public S3 bucket.

Interrupted downloads (network drop, shutdown) resume from the partial file
via HTTP Range requests, so the command can simply be re-run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import requests

from .config import DAY_FILES, RAW_DIR, S3_BASE

CHUNK = 1 << 20  # 1 MiB


def _remote_size(url: str) -> int:
    r = requests.head(url, timeout=30)
    r.raise_for_status()
    return int(r.headers["Content-Length"])


def download_file(name: str, dest_dir: Path = RAW_DIR) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = S3_BASE + name
    final = dest_dir / name
    part = dest_dir / (name + ".part")
    total = _remote_size(url)

    if final.exists() and final.stat().st_size == total:
        print(f"[skip] {name} already complete ({total/1e6:.0f} MB)")
        return final

    done = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={done}-"} if done else {}
    print(f"[get ] {name}: {done/1e6:.0f}/{total/1e6:.0f} MB", flush=True)
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        if done and r.status_code != 206:  # server ignored Range -> restart
            done = 0
        with open(part, "ab" if done else "wb") as f:
            last = done
            for chunk in r.iter_content(CHUNK):
                f.write(chunk)
                done += len(chunk)
                if done - last >= 200 * CHUNK:
                    print(f"       {name}: {done/total:5.1%}", flush=True)
                    last = done
    if part.stat().st_size != total:
        raise IOError(f"incomplete download for {name}; re-run to resume")
    part.replace(final)
    print(f"[done] {name}", flush=True)
    return final


def download_all(names: list[str] | None = None) -> list[Path]:
    out = []
    for name in names or DAY_FILES:
        for attempt in range(5):
            try:
                out.append(download_file(name))
                break
            except (requests.RequestException, IOError) as e:
                print(f"[retry {attempt+1}/5] {name}: {e}", file=sys.stderr, flush=True)
        else:
            raise RuntimeError(f"failed to download {name}")
    return out
