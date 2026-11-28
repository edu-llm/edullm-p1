"""Stop a score_reference run cleanly after a fixed number of checkpointed chunks.

score_reference.py already checkpoints every 65,536-row chunk to progress.json
and resumes from there, so a run can be cut at any chunk boundary without
losing work. install() wraps the module's _flush_completed_chunks: once this
process has checkpointed `max_chunks` chunks and rows remain, it exits 0. The
final (short) chunk is never cut, so the last job still runs the parity check
and writes the manifest.
"""

from __future__ import annotations

import sys


def install(sr, max_chunks: int) -> None:
    original = sr._flush_completed_chunks
    done = {"chunks": 0}

    def limited(output_root, memmap, rows, next_row, chunk_hashes, *args, **kwargs):
        before = len(chunk_hashes)
        result = original(output_root, memmap, rows, next_row, chunk_hashes, *args, **kwargs)
        done["chunks"] += len(chunk_hashes) - before
        if max_chunks > 0 and done["chunks"] >= max_chunks and next_row < rows:
            sr.LOG.info(
                "chunk budget (%d) reached at next_row=%d/%d; progress.json is current, exiting cleanly",
                max_chunks,
                next_row,
                rows,
            )
            sys.exit(0)
        return result

    sr._flush_completed_chunks = limited
