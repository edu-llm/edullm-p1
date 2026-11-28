#!/usr/bin/env python3
"""Per-chunk parallel scoring helpers (numpy only, no torch).

Layout under OUT_DIR:
  table/                 the main score table (scores.f32 + progress.json -> manifest.json)
  parallel/start_chunk   first chunk index handled by parallel workers
  parallel/claims/chunk-NNNNN/job   atomic claim (mkdir) written by the claiming job
  parallel/chunk-NNNNN/  a worker's private score_reference output root (progress.json,
                         manifest.json only: its scores are written straight into the main
                         table's rows through a redirected memmap, so no data is duplicated)
CLI:  claim | has_unclaimed | all_done | assemble   (all take --out OUT_DIR)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CHUNK_ROWS = 65_536
SEQ_LEN = 2048


def chunk_sha256(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()


def write_json_atomic(path: Path, payload) -> None:
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def chunk_dir(par: Path, i: int) -> Path:
    return par / f"chunk-{i:05d}"


def chunk_done(par: Path, i: int) -> bool:
    try:
        return bool(json.loads((chunk_dir(par, i) / "manifest.json").read_text()).get("complete"))
    except (FileNotFoundError, ValueError):
        return False


def job_active(job_id: str) -> bool:
    out = subprocess.run(
        ["squeue", "-h", "-j", str(job_id), "-o", "%T"], capture_output=True, text=True
    ).stdout.strip()
    return bool(out)


def layout(out_dir: Path, chunk_rows: int = CHUNK_ROWS):
    table = out_dir / "table"
    par = out_dir / "parallel"
    prog = json.loads((table / "progress.json").read_text())
    rows = int(prog["rows"])
    nchunks = -(-rows // chunk_rows)
    start = int((par / "start_chunk").read_text().strip())
    return table, par, rows, nchunks, start


def claim_next(par: Path, start: int, nchunks: int, job_id, is_active=job_active, now=time.time):
    """Return a chunk index this job now owns, 'ASSEMBLE' if every chunk is done, or 'NONE'."""
    claims = par / "claims"
    claims.mkdir(parents=True, exist_ok=True)
    if all(chunk_done(par, i) for i in range(start, nchunks)):
        return "ASSEMBLE"
    for i in range(start, nchunks):
        if chunk_done(par, i):
            continue
        try:
            os.mkdir(claims / f"chunk-{i:05d}")
        except FileExistsError:
            continue
        (claims / f"chunk-{i:05d}" / "job").write_text(str(job_id))
        return i
    for i in range(start, nchunks):  # take over claims whose job died without finishing
        if chunk_done(par, i):
            continue
        c = claims / f"chunk-{i:05d}"
        try:
            owner = (c / "job").read_text().strip()
        except FileNotFoundError:
            owner = ""
        if not owner:
            if now() - c.stat().st_mtime < 300:
                continue
        elif is_active(owner):
            continue
        try:
            os.rename(c, claims / f"stale-{i:05d}-{int(now())}-{os.getpid()}")
        except (FileNotFoundError, OSError):
            continue
        try:
            os.mkdir(c)
        except FileExistsError:
            continue
        (c / "job").write_text(str(job_id))
        return i
    return "NONE"


def has_unclaimed(par: Path, start: int, nchunks: int, is_active=job_active) -> bool:
    claims = par / "claims"
    for i in range(start, nchunks):
        if chunk_done(par, i):
            continue
        c = claims / f"chunk-{i:05d}"
        if not c.exists():
            return True
        try:
            owner = (c / "job").read_text().strip()
        except FileNotFoundError:
            continue
        if owner and not is_active(owner):
            return True
    return False


def install_memmap_redirect(np_module, private_scores: Path, main_scores: Path, total_rows: int,
                            seq_len: int, a: int, b: int) -> None:
    """Make the worker's private table memmap a view of rows [a, b) of the main table."""
    original = np_module.memmap
    private = Path(private_scores)

    def patched(filename, dtype=np.uint8, mode="r+", offset=0, shape=None, order="C"):
        if Path(filename) == private:
            if tuple(shape) != (b - a, seq_len):
                raise RuntimeError(f"unexpected private table shape {shape}, want {(b - a, seq_len)}")
            full = original(main_scores, dtype=np.float32, mode="r+", shape=(total_rows, seq_len))
            return full[a:b]
        return original(filename, dtype=dtype, mode=mode, offset=offset, shape=shape, order=order)

    np_module.memmap = patched


def assemble(out_dir, chunk_rows: int = CHUNK_ROWS, seq_len: int = SEQ_LEN, log=print) -> None:
    """Fold the workers' chunks into progress.json (verifying each chunk's bytes on disk)."""
    out = Path(out_dir)
    table, par, rows, nchunks, start = layout(out, chunk_rows)
    prog = json.loads((table / "progress.json").read_text())
    hashes = list(prog["chunk_sha256"])
    if len(hashes) < start:
        raise SystemExit(f"progress has {len(hashes)} chunks but parallel start is {start}")
    if int(prog["next_row"]) >= rows and len(hashes) == nchunks:
        log("progress already complete; nothing to assemble")
        return
    mm = np.memmap(table / "scores.f32", mode="r", dtype=np.float32, shape=(rows, seq_len))
    ce_sum = float(prog.get("ce_sum", 0.0))
    ce_count = int(prog.get("ce_count", 0))
    for i in range(len(hashes), nchunks):
        man = json.loads((chunk_dir(par, i) / "manifest.json").read_text())
        if not man.get("complete"):
            raise SystemExit(f"chunk {i} is not complete")
        a = i * chunk_rows
        b = min(a + chunk_rows, rows)
        arr = np.array(mm[a:b], dtype=np.float32, copy=True)
        h = chunk_sha256(arr)
        if man.get("chunk_sha256") != [h]:
            raise SystemExit(
                f"chunk {i}: bytes on disk do not match the worker's hash ({h[:12]} vs {man.get('chunk_sha256')})"
            )
        if not np.isfinite(arr).all():
            raise SystemExit(f"chunk {i}: non-finite values")
        ce_sum += float(arr[:, :-1].sum(dtype=np.float64))
        ce_count += int(arr.shape[0] * (arr.shape[1] - 1))
        hashes.append(h)
        new = dict(prog)
        new.update(next_row=b, chunk_sha256=hashes, ce_sum=ce_sum, ce_count=ce_count)
        write_json_atomic(table / "progress.json", new)
        log(f"assembled chunk {i}/{nchunks - 1} rows [{a},{b}) sha256={h[:12]}")
    log(f"assembly complete: {len(hashes)} chunks, next_row={rows}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["claim", "has_unclaimed", "all_done", "assemble"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--job", default="0")
    args = ap.parse_args(argv)
    if args.cmd == "assemble":
        assemble(args.out)
        return 0
    table, par, rows, nchunks, start = layout(args.out)
    if args.cmd == "claim":
        print(claim_next(par, start, nchunks, args.job))
        return 0
    if args.cmd == "has_unclaimed":
        return 0 if has_unclaimed(par, start, nchunks) else 1
    return 0 if all(chunk_done(par, i) for i in range(start, nchunks)) else 1


if __name__ == "__main__":
    sys.exit(main())
