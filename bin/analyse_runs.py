#!/usr/bin/env python3
"""Collect and compare the results of run_preproc_experiment.sh.

usage: analyze_runs.py [LOGROOT] [--warmup N] [--ns "40 45"] [--out PREFIX]
                       [--stripes] [--latex FILE] [--baseline LABEL]

Input  (one directory per parameter set, written by the shell script):
    LOGROOT/n-<n>_D-<D>/<label>_times.csv      --time_csv rows (one per run, in run order)
    LOGROOT/n-<n>_D-<D>/<label>_run_<i>.txt    --verbose log of run i
Every input is optional; whatever is missing is shown as '-'.

Output: tables on stdout, PREFIX_runs.csv (one line per run, all fields),
        PREFIX_summary.csv (median/min/max per set and label), optional LaTeX table.

The CSV phase columns are read from the CSV header, so it works for both trees
(baseline phases t_pvt/t_elim/..., new phases t_stripe/t_lanczos/...).
Edit STAGES to change how phases are grouped for the baseline-vs-new comparison.
"""
import argparse, csv, json, math, random, re, statistics as st
from pathlib import Path

# phase column -> comparable stage (edit if you disagree with the grouping)
STAGES = {
    "selection": ["t_stripe", "t_init_perm", "t_pvt"],
    "build":     ["t_build_rows", "t_pvt_transform", "t_rmac", "t_lz_setup"],
    "linalg":    ["t_elim", "t_lanczos", "t_poly"],
    "pack":      ["t_pack"],
    "search":    ["t_search"],
}
META = {"variant", "n", "m", "k", "D", "d", "seed", "status"}

# ----------------------------------------------------------------- log parsing
RX = {
    "alg2":   re.compile(r"rows: (\d+) \((\d+) added at the end\), non-linear columns: (\d+), removed by the criterion: (\d+)"),
    "rows_all": re.compile(r"rows used: (\d+)"),
    "stripe": re.compile(r"\((\d+),(\d+)\)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$"),
    "mk":     re.compile(r"Mk: (\d+) x (\d+), (\d+) non-zeros \(([\d.]+) per row\)"),
    "gpumem": re.compile(r"GPU memory: ([\d.]+) MB"),
    "iters":  re.compile(r"(\d+) iterations in ([\d.]+) s"),
    "kernel": re.compile(r"kernel vectors: (\d+), independent polynomials: (\d+)"),
    "polys":  re.compile(r"\[\+\] (\d+) independent polynomials \((\d+) wanted\)"),
    "maxeq":  re.compile(r"maximal number of equations that can be extracted: (\d+)"),
    "split":  re.compile(r"2\^(\d+) assignments per thread block, 2\^(\d+) thread blocks"),
    "smem":   re.compile(r"shared memory per block: ([\d.]+) KB"),
    "gl":     re.compile(r"finished (\d+) of (\d+) launches, 2\^(\d+) assignments each, in ([\d.]+) s; (\d+) candidates"),
    "cpus":   re.compile(r"finished (\d+) of (\d+) blocks, (\d+) assignments, in ([\d.]+) s"),
    "cand":   re.compile(r"number of solution candidates: (\d+)"),
    "hwm":    re.compile(r"VmHWM:\s+(\d+)\s*kB"),
    "exit":   re.compile(r"\[exit\] (\d+)"),
    "kv":     re.compile(r"(\w+)=(\S+)"),
}


def parse_log(path):
    f = {}
    stripes, lz_iter, lz_sec, lz_runs = [], 0, 0.0, 0
    hwm = 0
    if not path.exists():
        return f
    for line in path.read_text(errors="replace").splitlines():
        m = RX["stripe"].search(line)
        if m:
            stripes.append([int(x) for x in m.groups()])
            continue
        if (m := RX["alg2"].search(line)):
            f["rows_used"], f["rows_topup"], f["nl_cols"], f["removed"] = map(int, m.groups())
        elif (m := RX["rows_all"].search(line)):
            f["rows_used"] = int(m.group(1))
        if (m := RX["mk"].search(line)):
            f["mk_rows"], f["mk_cols"], f["mk_nnz"] = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if (m := RX["gpumem"].search(line)):
            f["lz_gpu_mb"] = float(m.group(1))
        if (m := RX["iters"].search(line)):
            lz_iter += int(m.group(1)); lz_sec += float(m.group(2)); lz_runs += 1
        if (m := RX["kernel"].search(line)):
            f["kernel_vecs"] = f.get("kernel_vecs", 0) + int(m.group(1))
        if (m := RX["polys"].search(line)):
            f["polys"], f["polys_wanted"] = int(m.group(1)), int(m.group(2))
        if (m := RX["maxeq"].search(line)):
            f["max_eqs"] = int(m.group(1))
        if (m := RX["split"].search(line)):
            f["tf_kf"] = int(m.group(1)) + int(m.group(2))     # log2 of assignments per launch
        if (m := RX["smem"].search(line)):
            f["smem_kb"] = float(m.group(1))
        if (m := RX["gl"].search(line)):
            done, tot, lg, secs, cand = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4)), int(m.group(5))
            f.update(launches_done=done, launches_total=tot, search_secs=secs, candidates=cand,
                     assignments=done * 2 ** lg, search_kind="gpu")
        if (m := RX["cpus"].search(line)):
            done, tot, ass, secs = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
            f.update(launches_done=done, launches_total=tot, search_secs=secs, assignments=ass,
                     search_kind="cpu")
        if (m := RX["cand"].search(line)):
            f["candidates"] = int(m.group(1))
        if (m := RX["hwm"].search(line)):
            hwm = max(hwm, int(m.group(1)))
        if (m := RX["exit"].search(line)):
            f["exit_code"] = int(m.group(1))
        if "[+] solution found" in line:
            f["found"] = 1
        elif "[-] solution not found" in line:
            f["found"] = 0
        if "[PREPROC]" in line:                                  # logging patch of the baseline
            for k, v in RX["kv"].findall(line):
                f["pp_" + k] = v
    if stripes:
        f["stripes"] = json.dumps(stripes)
    if lz_runs:
        f.update(lz_iters=lz_iter, lz_runs=lz_runs, lz_iter_secs=lz_sec)
    if hwm:
        f["vmhwm_mb"] = hwm / 1024.0
    if f.get("assignments") and f.get("search_secs"):
        f["assign_per_s"] = f["assignments"] / f["search_secs"]
    if f.get("launches_total") and f.get("launches_done"):
        f["sweep_fraction"] = f["launches_done"] / f["launches_total"]
    return f


NEW_PHASES = ["t_stripe", "t_lz_setup", "t_lanczos", "t_poly", "t_search"]


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd, None)
        if header is None:
            return []
        # older timing.c had names for only 7 of the 12 phases; the other columns are
        # written as '(null)' and are, in enum order, the five newest phases
        nulls = [i for i, h in enumerate(header) if h in ("(null)", "")]
        if len(nulls) == len(NEW_PHASES):
            for i, name in zip(nulls, NEW_PHASES):
                header[i] = name
        return [dict(zip(header, row)) for row in rd if row]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None

# ------------------------------------------------------------------- collection


def collect(root, warmup, ns):
    runs = []
    for d in sorted(root.glob("n-*_D-*")):
        m = re.match(r"n-(\d+)_D-(\d+)$", d.name)
        if not m:
            continue
        n, D = map(int, m.groups())
        if ns and n not in ns:
            continue
        labels = sorted({re.sub(r"_times\.csv$", "", p.name) for p in d.glob("*_times.csv")} |
                        {re.sub(r"_run_\d+\.txt$", "", p.name) for p in d.glob("*_run_*.txt")})
        for label in labels:
            rows = read_csv(d / f"{label}_times.csv")
            logs = sorted(d.glob(f"{label}_run_*.txt"), key=lambda p: int(re.search(r"_run_(\d+)", p.name).group(1)))
            count = max(len(rows), len(logs))
            if rows and logs and len(rows) != len(logs):
                print(f"warning: {d.name}/{label}: {len(rows)} CSV rows but {len(logs)} logs; aligning by order")
            for i in range(count):
                km, dm = re.search(r"_k(\d+)", label), re.search(r"_d(\d+)", label)
                rec = {"set": d.name, "n": n, "D": D, "label": label, "run": i + 1,
                       "k_label": int(km.group(1)) if km else None, "d_label": int(dm.group(1)) if dm else 1,
                       "warmup": int(i < warmup)}
                if i < len(rows):
                    for key, v in rows[i].items():
                        rec[key] = v if key in META else num(v)
                    # the CSV t_prep of some builds still contains the search: recompute it
                    if isinstance(rec.get("t_search"), float):
                        rec["t_prep"] = sum(v for k2, v in rec.items() if k2.startswith("t_") and
                                            k2 not in ("t_prep", "t_wall", "t_search") and isinstance(v, float))
                else:
                    rec["status"] = "missing"            # process killed before atexit (OOM?)
                rec.update(parse_log(d / f"{label}_run_{i + 1}.txt"))
                # search time to full sweep: extrapolate when the search stopped at the solution
                ts = rec.get("t_search")
                fr = rec.get("sweep_fraction")
                if ts and fr and rec.get("found") == 1:
                    rec["t_search_full_est"] = ts / fr
                elif ts and rec.get("found") == 0:
                    rec["t_search_full_est"] = ts
                rec["t_nosearch_wall"] = (rec["t_wall"] - ts) if rec.get("t_wall") and ts else rec.get("t_wall")
                runs.append(rec)
    return runs


def stage_times(rec):
    out = {}
    for s, cols in STAGES.items():
        vals = [rec[c] for c in cols if isinstance(rec.get(c), float)]
        out["s_" + s] = sum(vals) if vals else None
    return out

# --------------------------------------------------------------------- statistics


def med(v):
    v = [x for x in v if isinstance(x, (int, float)) and not math.isnan(x)]
    return st.median(v) if v else None


def iqr(v):
    v = sorted(x for x in v if isinstance(x, (int, float)))
    if len(v) < 4:
        return None
    q = st.quantiles(v, n=4)
    return q[2] - q[0]


def boot_ratio_ci(a, b, B=10000, seed=1):
    """95% bootstrap CI of median(a)/median(b) from paired (or unpaired) samples."""
    a = [x for x in a if x]; b = [x for x in b if x]
    if len(a) < 3 or len(b) < 3:
        return None
    rnd = random.Random(seed)
    rs = sorted(st.median(rnd.choices(a, k=len(a))) / st.median(rnd.choices(b, k=len(b))) for _ in range(B))
    return rs[int(0.025 * B)], rs[int(0.975 * B)]


def fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:,.{nd}f}" if abs(v) < 1e6 else f"{v:.3e}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def table(rows, header):
    tab = [header] + [([fmt(c) if not isinstance(c, str) else c for c in r] + ["-"] * len(header))[:len(header)] for r in rows]
    w = [max(len(r[i]) for r in tab) for i in range(len(header))]
    return "\n".join("  ".join(c.rjust(w[i]) if i else c.ljust(w[i]) for i, c in enumerate(r)) for r in tab)

# ------------------------------------------------------------------------ report


def report(runs, base_prefix, show_stripes):
    by_set = {}
    for r in runs:
        r.update(stage_times(r))
        by_set.setdefault(r["set"], {}).setdefault(r["label"], []).append(r)
    summary, latex = [], []
    for sname, labs in by_set.items():
        base_label = next((l for l in sorted(labs) if l.startswith(base_prefix)), None)
        labels = sorted(labs, key=lambda l: (l != base_label, l))
        good = {l: [r for r in labs[l] if not r["warmup"] and r.get("status") == "ok"] for l in labels}
        allr = {l: [r for r in labs[l] if not r["warmup"]] for l in labels}
        ref = good.get(base_label) or []
        print(f"\n=== {sname}  (runs counted: " + ", ".join(f"{l}: {len(good[l])} ok / {len(allr[l])}" for l in labels) + ") ===")

        def row(name, key, nd=2, ratio=False):
            vals = [med([r.get(key) for r in good[l]]) for l in labels]
            if all(v is None for v in vals):
                return None
            line = [name] + vals
            if ratio:
                b = vals[0] if labels[0] == base_label else None
                line += [(b / v if (b and v) else None) for v in vals[1:]] if b else []
            return line

        hdr = ["median [s]"] + labels + (["x " + l for l in labels[1:]] if labels[0] == base_label else [])
        phase_cols = [c for c in {k for rs in good.values() for r in rs for k in r if k.startswith("t_")} if
                      any(med([r.get(c) for r in good[l]]) for l in labels)]
        order = [c for cols in STAGES.values() for c in cols] + ["t_prep", "t_wall", "t_search_full_est", "t_nosearch_wall"]
        phase_cols = sorted(set(phase_cols) | {"t_prep", "t_wall"}, key=lambda c: order.index(c) if c in order else 99)
        rows = [row(c, c, ratio=True) for c in phase_cols] + [row("stage:" + s, "s_" + s, ratio=True) for s in STAGES]
        print(table([r for r in rows if r and any(v for v in r[1:len(labels) + 1])], hdr))

        extra = [("rows_used", "rows used"), ("nl_cols", "non-linear cols"), ("removed", "removed by criterion"),
                 ("mk_nnz", "Mk non-zeros"), ("lz_gpu_mb", "Lanczos GPU MB"), ("lz_iters", "Lanczos iterations"),
                 ("lz_runs", "Lanczos runs"), ("polys", "polynomials"), ("polys_wanted", "polys wanted"),
                 ("pp_rows_pool", "[PREPROC] rows_pool"), ("pp_corank", "[PREPROC] corank"),
                 ("assign_per_s", "assignments/s"), ("sweep_fraction", "sweep fraction done"),
                 ("candidates", "search candidates"), ("found", "solution found"),
                 ("vmhwm_mb", "peak RAM MB (VmHWM)")]
        erows = []
        for key, name in extra:
            vals = [med([num(r.get(key)) for r in allr[l]]) for l in labels]
            if any(v is not None for v in vals):
                vals = [int(v) if isinstance(v, float) and v.is_integer() else v for v in vals]
                erows.append([name] + vals)
        if erows:
            print("\n" + table(erows, ["counts / memory"] + labels))

        # reps spread and CI of the preprocessing speed-up
        if ref:
            for l in labels:
                if l == base_label or not good[l]:
                    continue
                a, b = [r.get("t_prep") for r in ref], [r.get("t_prep") for r in good[l]]
                ci = boot_ratio_ci(a, b)
                sp = (med(a) / med(b)) if med(a) and med(b) else None
                print(f"\nspeed-up t_prep {base_label}/{l}: {fmt(sp)}" + (f"   95% bootstrap CI [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "   (CI needs >= 3 runs each)")
                      + f"   IQR {base_label}: {fmt(iqr(a))} s, {l}: {fmt(iqr(b))} s")
        flagged = [r for l in labels for r in allr[l] if r.get("status") != "ok" or r.get("exit_code", 0) != 0]
        for r in flagged:
            print(f"note: {r['label']} run {r['run']}: status={r.get('status')} exit={r.get('exit_code', '-')}")
        if show_stripes:
            for l in labels:
                rs = [r for r in good[l] if r.get("stripes")]
                if rs:
                    print(f"\nstripes {l} (D,d  columns  candidates  removed  rows):")
                    for s in json.loads(rs[0]["stripes"]):
                        print("  (%d,%d) %10d %10d %8d %10d" % tuple(s))

        for l in labels:
            rec = {"set": sname, "label": l, "runs_ok": len(good[l]), "runs_total": len(allr[l])}
            keys = {k for r in good[l] for k, v in r.items() if isinstance(v, (int, float))} - {"run", "warmup", "n", "m", "k", "D", "d", "seed"}
            for k in sorted(keys):
                vals = [r.get(k) for r in good[l]]
                rec[k + "_med"] = med(vals)
                rec[k + "_min"] = min((v for v in vals if isinstance(v, (int, float))), default=None)
                rec[k + "_max"] = max((v for v in vals if isinstance(v, (int, float))), default=None)
            summary.append(rec)
        latex.append((sname, labels, base_label, {l: (med([r.get("rows_used") for r in good[l]]), med([r.get("t_prep") for r in good[l]]),
                                             med([r.get("t_wall") for r in good[l]])) for l in labels}))
    return summary, latex


def write_csv(path, recs):
    keys = sorted({k for r in recs for k in r}, key=lambda k: (k not in ("set", "label", "run", "warmup"), k))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(recs)


def write_latex(path, latex):
    out = ["\\begin{tabular}{@{}llrrrr@{}}", "\\toprule",
           "set & variant & rows & $t_{\\text{prep}}$ [s] & $t_{\\text{wall}}$ [s] & speed-up \\\\", "\\midrule"]
    for sname, labels, base_label, d in latex:
        b = d.get(base_label, (None, None, None))[1]
        for l in labels:
            rows, tp, tw = d[l]
            sp = f"{b / tp:.2f}" if b and tp and l != base_label else "--"
            name, lab = sname.replace("_", " "), l.replace("_", "\\_")
            out.append(f"{name} & {lab} & {fmt(rows, 0)} & {fmt(tp)} & {fmt(tw)} & {sp} \\\\")
        out.append("\\midrule")
    out[-1:] = ["\\bottomrule", "\\end{tabular}"]
    Path(path).write_text("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default="logs")
    ap.add_argument("--warmup", type=int, default=0, help="first N runs of each variant are ignored")
    ap.add_argument("--ns", default="", help='only these n, e.g. "40 45"')
    ap.add_argument("--out", default=None, help="prefix of the CSV outputs (default ROOT/results)")
    ap.add_argument("--baseline", default="baseline", help="labels starting with this are the reference")
    ap.add_argument("--stripes", action="store_true", help="print the per-stripe table of the new variants")
    ap.add_argument("--latex", default=None, help="write a booktabs summary table to this file")
    a = ap.parse_args()
    root = Path(a.root)
    runs = collect(root, a.warmup, {int(x) for x in a.ns.split()})
    if not runs:
        raise SystemExit(f"no runs found under {root}")
    summary, latex = report(runs, a.baseline, a.stripes)
    pre = a.out or str(root / "results")
    write_csv(pre + "_runs.csv", runs)
    write_csv(pre + "_summary.csv", summary)
    if a.latex:
        write_latex(a.latex, latex)
    print(f"\nwrote {pre}_runs.csv, {pre}_summary.csv" + (f", {a.latex}" if a.latex else ""))


if __name__ == "__main__":
    main()