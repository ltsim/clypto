#!/usr/bin/env python
"""Turn the two comparison JSONs (fidelity + performance) into markdown tables.

    python benchmarks/analyze_comparison.py --fidelity comparison-fidelity.json \
        --performance comparison-performance.json --out docs/comparison.md

Two things the raw scripts do not give you directly:

+ **Exact-match fraction** per class/problem -- the share of seeds where clypto and mealpy-lts
  return bit-identical fitness. ``docs/audit.md`` asks for this next to the paired t-statistic:
  ``OriginalWCA`` matched exactly on 7/20 seeds yet stayed under ``tol``, so the t-stat alone
  hides a divergence that the exact-match rate makes obvious.
+ **Speedup distribution** vs mealpy-lts (not just the sequential/batch ratio ``bench_collection``
  prints), with the classes mealpy-lts could not run at all counted separately -- those are not
  speedups, they are coverage.
"""
import argparse
import json
import statistics
from pathlib import Path


def pct(x, n):
    return 100.0 * x / n if n else 0.0


def fmt(x, nd=3):
    return f"{x:.{nd}g}" if x is not None else "-"


# --------------------------------------------------------------------------- fidelity

def exact_match(c_fits, m_fits):
    """Seeds where both ran and produced bit-identical fitness."""
    pairs = [(c, m) for c, m in zip(c_fits, m_fits, strict=True) if c is not None and m is not None]
    if not pairs:
        return None, 0
    same = sum(1 for c, m in pairs if c == m)
    return same / len(pairs), len(pairs)


def fidelity_tables(data):
    clypto, mealpy, flags = data["clypto"], data["mealpy"], data["flags"]
    names = sorted(set(clypto) | set(mealpy))
    per_class = []
    for name in names:
        c_row, m_row = clypto.get(name), mealpy.get(name)
        if c_row is None or m_row is None:
            per_class.append({"name": name, "matched": None, "n": 0, "flag": "missing_side"})
            continue
        fracs, total_pairs = [], 0
        for prob in sorted(set(c_row) | set(m_row)):
            f, n = exact_match(c_row.get(prob, []), m_row.get(prob, []))
            if f is not None:
                fracs.append(f)
                total_pairs += n
        entry = flags.get(name, {})
        flag_bits = sorted({v.get("flag") for v in entry.values() if isinstance(v, dict) and "flag" in v} | ({entry["flag"]} if "flag" in entry else set()))
        per_class.append({
            "name": name,
            "matched": statistics.fmean(fracs) if fracs else None,
            "n": total_pairs,
            "flag": ", ".join(flag_bits) if flag_bits else "",
        })

    clean = [e for e in per_class if e["matched"] is not None]
    perfect = [e for e in clean if e["matched"] == 1.0]
    zero = [e for e in clean if e["matched"] == 0.0]
    flagged = [e for e in per_class if e["flag"]]

    print(f"\n### Fidelity ({len(per_class)} classes)\n")
    print(f"| metric | value |")
    print(f"|---|---|")
    print(f"| classes compared | {len(per_class)} |")
    print(f"| flagged by the paired t-test | {len(flagged)} ({pct(len(flagged), len(per_class)):.1f}%) |")
    print(f"| bit-identical on **every** seed | {len(perfect)} ({pct(len(perfect), len(clean)):.1f}% of {len(clean)}) |")
    print(f"| identical on **no** seed | {len(zero)} ({pct(len(zero), len(clean)):.1f}%) |")
    print(f"| median exact-match fraction | {statistics.median(e['matched'] for e in clean):.3f} |")

    print("\n**Flagged classes**\n")
    print("| class | flag | exact-match | seeds |")
    print("|---|---|---|---|")
    for e in sorted(flagged, key=lambda e: (e["flag"], e["name"])):
        m = "-" if e["matched"] is None else f"{e['matched']:.2f}"
        print(f"| `{e['name']}` | {e['flag']} | {m} | {e['n']} |")

    print("\n**Flagged by the t-test but bit-identical on most seeds** (the case `audit.md` warns about)\n")
    print("| class | exact-match | seeds |")
    print("|---|---|---|")
    missed = [e for e in flagged if e["matched"] is not None and e["matched"] >= 0.5]
    for e in sorted(missed, key=lambda e: -e["matched"]):
        print(f"| `{e['name']}` | {e['matched']:.2f} | {e['n']} |")
    if not missed:
        print("| - | - | - |")

    worst = sorted((e for e in clean if e["matched"] < 0.5), key=lambda e: e["matched"])
    print("\n**Lowest exact-match rates**\n")
    print("| class | exact-match | seeds | flag |")
    print("|---|---|---|---|")
    for e in worst[:25]:
        print(f"| `{e['name']}` | {e['matched']:.2f} | {e['n']} | {e['flag'] or '-'} |")
    return per_class, flagged


# ------------------------------------------------------------------------ performance

def performance_tables(data, bins=(0.9, 1.5, 3, 10)):
    rows = data["rows"]
    usable = {n: r for n, r in rows.items() if "error" not in r}
    with_mealpy = {n: r for n, r in usable.items() if "mealpy" in r}
    errors = {n: r["error"] for n, r in rows.items() if "error" in r}

    seq_speed = [r["mealpy"] / r["sequential"] for r in with_mealpy.values()]
    batch_speed = [r["mealpy"] / r["batch"] for r in with_mealpy.values()]

    print(f"\n### Performance ({len(rows)} classes)\n")
    print("| metric | value |")
    print("|---|---|")
    print(f"| classes with a clypto timing | {len(usable)} |")
    print(f"| classes mealpy-lts also ran | {len(with_mealpy)} |")
    print(f"| classes clypto ran but mealpy-lts did not | {len(usable) - len(with_mealpy)} |")
    print(f"| clypto errors | {len(errors)} |")
    if seq_speed:
        print(f"| **median speedup vs mealpy-lts (sequential)** | **x{statistics.median(seq_speed):.2f}** |")
        print(f"| speedup range (sequential) | x{min(seq_speed):.2f} – x{max(seq_speed):.2f} |")
        print(f"| median speedup vs mealpy-lts (batched) | x{statistics.median(batch_speed):.2f} |")
        slower = sum(1 for s in seq_speed if s < 1.0)
        print(f"| classes where clypto is slower than mealpy-lts | {slower} ({pct(slower, len(seq_speed)):.1f}%) |")
        print(f"| geometric-mean speedup (sequential) | x{statistics.geometric_mean(seq_speed):.2f} |")

    print("\n**Speedup vs mealpy-lts (sequential clypto)**\n")
    print("| bucket | classes | share |")
    print("|---|---|---|")
    edges = list(bins)
    buckets = {f"{lo:g}x" if hi is None else f"{lo:g}–{hi:g}x": [] for lo, hi in zip([None] + edges, edges + [None])}
    # simpler: explicit buckets
    labels = [f"<{edges[0]:g}x"] + [f"{edges[i]:g}–{edges[i+1]:g}x" for i in range(len(edges) - 1)] + [f"≥{edges[-1]:g}x"]
    acc = {lab: [] for lab in labels}
    for n, s in zip(with_mealpy, seq_speed):
        if s < edges[0]:
            acc[labels[0]].append(n)
        else:
            for i in range(len(edges) - 1):
                if edges[i] <= s < edges[i + 1]:
                    acc[labels[i + 1]].append(n)
                    break
            else:
                acc[labels[-1]].append(n)
    for lab in labels:
        print(f"| {lab} | {len(acc[lab])} ({pct(len(acc[lab]), len(seq_speed)):.1f}%) | {', '.join(f'`{x}`' for x in sorted(acc[lab])[:6])}{' …' if len(acc[lab]) > 6 else ''} |")

    print("\n**Slowest clypto-vs-mealpy ratios** (closest to or below parity)\n")
    print("| class | mealpy (s) | clypto seq (s) | speedup | batch (s) |")
    print("|---|---|---|---|---|")
    ranked = sorted(with_mealpy.items(), key=lambda kv: kv[1]["mealpy"] / kv[1]["sequential"])
    for n, r in ranked[:20]:
        print(f"| `{n}` | {r['mealpy']:.3f} | {r['sequential']:.3f} | x{r['mealpy']/r['sequential']:.2f} | {r.get('batch', 0):.3f} |")

    print("\n**Biggest clypto wins**\n")
    print("| class | mealpy (s) | clypto seq (s) | speedup |")
    print("|---|---|---|---|")
    for n, r in ranked[-15:][::-1]:
        print(f"| `{n}` | {r['mealpy']:.3f} | {r['sequential']:.3f} | x{r['mealpy']/r['sequential']:.2f} |")

    if errors:
        print("\n**clypto errors**\n")
        for n, e in sorted(errors.items()):
            print(f"- `{n}`: {e}")
    return ranked, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fidelity", default="")
    ap.add_argument("--performance", default="")
    args = ap.parse_args()

    if args.fidelity:
        fidelity_tables(json.loads(Path(args.fidelity).read_text()))
    if args.performance:
        performance_tables(json.loads(Path(args.performance).read_text()))


if __name__ == "__main__":
    main()
