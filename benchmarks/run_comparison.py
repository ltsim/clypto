#!/usr/bin/env python
"""Chunked, resumable driver for the mealpy-lts comparison (fidelity + performance).

    python benchmarks/run_comparison.py --kind fidelity --mealpy-python /path/venv/bin/python
    python benchmarks/run_comparison.py --kind performance --mealpy-python /path/venv/bin/python

Both underlying scripts write their JSON only on success, so a killed run loses everything.
This driver splits the 243 classes into ``--chunks`` groups, runs one chunk at a time into
``<out>.chunks/chunk-<i>.json`` and merges whatever completed into ``<out>``. A chunk whose file
already exists is skipped, so re-running after an interruption only pays for the missing chunks.

``fidelity`` and ``performance`` must not run at the same time: the performance timings need an
otherwise idle machine, and the fidelity run is CPU-saturating.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent


def all_names(python):
    """Class names, straight from the installed clypto, so the driver matches the scripts."""
    code = "import json,sys;sys.path.insert(0,%r);import clypto as cy;print(json.dumps(sorted(cy.get_all_optimizers())))" % str(REPO)
    out = subprocess.run([python, "-c", code], capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def chunked(names, n_chunks):
    size = (len(names) + n_chunks - 1) // n_chunks
    return [names[i : i + size] for i in range(0, len(names), size)]


def run_chunk(kind, names, chunk_path, mealpy_python, seeds, repeats, epoch, pop):
    """Run one chunk. Returns True when the chunk produced a JSON file."""
    if kind == "fidelity":
        names_file = chunk_path.with_suffix(".names.json")
        names_file.write_text(json.dumps(names))
        cmd = [
            sys.executable, str(BENCH / "bench_correctness.py"),
            "--mealpy-python", mealpy_python,
            "--seeds", str(seeds),
            "--names-file", str(names_file),
            "--out", str(chunk_path),
        ]
    else:
        # bench_collection has no --names-file, so scope it with an exact alternation.
        cmd = [
            sys.executable, str(BENCH / "bench_collection.py"),
            "--mealpy-python", mealpy_python,
            "--repeats", str(repeats),
            "--epoch", str(epoch),
            "--pop", str(pop),
            "--only", "^(?:%s)$" % "|".join(re.escape(n) for n in names),
            "--out", str(chunk_path),
        ]
    env = {"PYTHONPATH": str(REPO), **__import__("os").environ}
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    tail = (proc.stdout or "").strip().splitlines()[-1] if (proc.stdout or "").strip() else ""
    print(f"    [{dt:7.1f}s] rc={proc.returncode} {tail[:150]}", flush=True)
    if proc.returncode:
        print("    stderr:", (proc.stderr or "")[-600:], file=sys.stderr, flush=True)
    return proc.returncode == 0 and chunk_path.exists()


def merge(kind, chunks_dir, out_path):
    files = sorted(chunks_dir.glob("chunk-*.json"))
    if kind == "fidelity":
        merged = {"args": {}, "clypto": {}, "mealpy": {}, "flags": {}}
        for f in files:
            data = json.loads(f.read_text())
            for key in ("clypto", "mealpy", "flags"):
                merged[key].update(data.get(key, {}))
            merged["args"] = data.get("args", merged["args"])
    else:
        merged = {"args": {}, "rows": {}}
        for f in files:
            data = json.loads(f.read_text())
            merged["rows"].update(data.get("rows", {}))
            merged["args"] = data.get("args", merged["args"])
    merged["chunks"] = [f.name for f in files]
    out_path.write_text(json.dumps(merged, indent=1))
    return merged, len(files)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=("fidelity", "performance"), required=True)
    ap.add_argument("--mealpy-python", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--chunks", type=int, default=8, help="number of chunks (also the resume granularity)")
    ap.add_argument("--seeds", type=int, default=30, help="fidelity: seeds per class")
    ap.add_argument("--repeats", type=int, default=3, help="performance: timed repeats per class")
    ap.add_argument("--epoch", type=int, default=200, help="performance: epochs")
    ap.add_argument("--pop", type=int, default=50, help="performance: population size")
    ap.add_argument("--only-merge", action="store_true", help="just merge existing chunks and exit")
    args = ap.parse_args()

    out = Path(args.out or f"comparison-{args.kind}.json")
    chunks_dir = out.parent / (out.stem + ".chunks")
    chunks_dir.mkdir(parents=True, exist_ok=True)

    if not args.only_merge:
        names = all_names(sys.executable)
        groups = chunked(names, args.chunks)
        print(f"{args.kind}: {len(names)} classes in {len(groups)} chunks", flush=True)
        for i, group in enumerate(groups, 1):
            chunk_path = chunks_dir / f"chunk-{i:02d}.json"
            if chunk_path.exists():
                print(f"  chunk {i}/{len(groups)} already done, skipping", flush=True)
                continue
            print(f"  chunk {i}/{len(groups)} ({len(group)} classes)", flush=True)
            if not run_chunk(args.kind, group, chunk_path, args.mealpy_python, args.seeds, args.repeats, args.epoch, args.pop):
                print(f"  chunk {i} FAILED — leaving it out; re-run to retry", file=sys.stderr, flush=True)

    merged, n = merge(args.kind, chunks_dir, out)
    if args.kind == "fidelity":
        print(f"\nmerged {n} chunks -> {out}: {len(merged['clypto'])} classes, {len(merged['flags'])} flagged")
    else:
        good = {k: v for k, v in merged["rows"].items() if "error" not in v}
        print(f"\nmerged {n} chunks -> {out}: {len(merged['rows'])} rows, {len(good)} usable")


if __name__ == "__main__":
    main()
