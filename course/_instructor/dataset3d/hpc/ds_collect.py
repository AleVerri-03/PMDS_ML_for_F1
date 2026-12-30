"""Collect a Sobol campaign of the IFW dataset (pilot or full): one table of inputs and outputs, and the
numbers that decide the full run (stable fraction, iterations, cost).

    python ds_collect.py <ds_plan.csv> <campaign_dir> [--rows 1-32] [--level L0] [--np 6]

Writes into campaign_dir: ds_results.csv (8 inputs + CL, CD, quality flags, cost per case) and ds_summary.md.
Quality class of a finished case:
  steady      autostop 'converged', 'oscillating' or 'wander' (conv3d-v2): a regime value (wander: +-0.4 %);
  slow        reached the iteration cap with CL half-amplitude <= 1 % (should not happen with conv3d-v2);
  unsteady    autostop 'unsteady' or CL half-amplitude > 1 % (separation; the mean CL is not a regime value).
Unsteady cases (13/12/2026): CL, CD, CL_amp_pct are recomputed on the last min(1500, n/2) iterations (autostop v3
runs them to 3000), with CL_drift_pct (mean of the 2nd half minus the 1st half of that window) and CL_std_pct.
CL_unc_pct = max(|CL_drift_pct|, CL_std_pct) is the declared uncertainty of the label. rerun = 1 when the window
is not stationary (|CL_drift_pct| > 3 %) or the oscillation is wide (CL_std_pct > 4.5 %): those cases keep their
row but are to be rerun (longer, or transient) after the dataset is complete.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oat_collect import load_case  # noqa: E402

INPUTS = ["dz_mm", "dpitch_deg", "rot_flap1", "rot_flap2", "twist_flap1", "twist_flap2", "camber_main", "camber2_main"]


RERUN_DRIFT_PCT, RERUN_STD_PCT, UNSTEADY_WINDOW = 3.0, 4.5, 1500


def unsteady_label(d: Path) -> dict:
    """Mean over the last min(1500, n/2) iterations of coeffs_total, its drift between halves and spread."""
    f = sorted(d.glob("postProcessing/coeffs_total/*/coefficient.dat"))
    if not f:
        return {}
    hdr, rows = None, []
    for line in f[-1].read_text().splitlines():
        if line.startswith("# Time"):
            hdr = line[1:].split()
        elif line.strip() and not line.startswith("#"):
            rows.append(line.split())
    i_cl, i_cd = hdr.index("Cl"), hdr.index("Cd")
    cl = [float(r[i_cl]) for r in rows]
    cd = [float(r[i_cd]) for r in rows]
    n = min(UNSTEADY_WINDOW, len(cl) // 2)
    w, wd = cl[-n:], cd[-n:]
    m, h = st.mean(w), n // 2
    out = {"CL": m, "CD": st.mean(wd), "CL_amp_pct": 100 * (max(w) - min(w)) / 2 / abs(m),
           "CD_amp_pct": 100 * (max(wd) - min(wd)) / 2 / abs(st.mean(wd)),
           "CL_drift_pct": 100 * (st.mean(w[h:]) - st.mean(w[:h])) / abs(m),
           "CL_std_pct": 100 * st.pstdev(w) / abs(m), "label_window": n}
    out["LD"] = out["CL"] / out["CD"]
    out["CL_unc_pct"] = max(abs(out["CL_drift_pct"]), out["CL_std_pct"])
    out["rerun"] = int(abs(out["CL_drift_pct"]) > RERUN_DRIFT_PCT or out["CL_std_pct"] > RERUN_STD_PCT)
    return out


URANS_WINDOW_S = 0.2     # urans-v1: labels = time average over the last 0.2 s of the transient (c/U = 0.01 s)
URANS_OK_STD_PCT, URANS_OK_DRIFT_PCT = 1.5, 1.5


def urans_label(d: Path) -> dict:
    """URANS rerun of a case (campaign <name>_urans, urans-v1): time-weighted means of CL, CD over the last 0.2 s
    of pimpleFoam, std and drift (2nd minus 1st half of that window) in % of the mean; urans_ok when both small."""
    if not d.exists() or not (d / "STATUS").exists() or (d / "STATUS").read_text().strip() != "done":
        return {}
    f = sorted((p for p in d.glob("postProcessing/coeffs_total/*/coefficient.dat") if p.parent.name != "0"),
               key=lambda p: float(p.parent.name))
    if not f:
        return {}
    t0 = float(f[0].parent.name)               # start of the transient; later dirs = restarts that extended it
    hdr, rows = None, []
    for fi in f:
        for line in fi.read_text().splitlines():
            if line.startswith("# Time"):
                hdr = line[1:].split()
            elif line.strip() and not line.startswith("#") and (not rows or float(line.split()[0]) > float(rows[-1][0])):
                rows.append(line.split())
    i_cl, i_cd = hdr.index("Cl"), hdr.index("Cd")
    t = [float(r[0]) - t0 for r in rows]
    cl = [float(r[i_cl]) for r in rows]
    cd = [float(r[i_cd]) for r in rows]
    T = t[-1]

    def tmean(y, a, b):
        num = den = 0.0
        for k in range(1, len(t)):
            if t[k] > a and t[k] <= b:
                dt = t[k] - t[k - 1]
                num += y[k] * dt
                den += dt
        return num / den if den else float("nan")
    a = T - URANS_WINDOW_S
    m_cl, m_cd = tmean(cl, a, T), tmean(cd, a, T)
    w = [c for tt, c in zip(t, cl) if tt > a]
    out = {"CL_urans": m_cl, "CD_urans": m_cd, "LD_urans": m_cl / m_cd, "urans_T_s": round(T, 4),
           "CL_urans_std_pct": 100 * st.pstdev(w) / abs(m_cl),
           "CL_urans_drift_pct": 100 * (tmean(cl, a + URANS_WINDOW_S / 2, T) - tmean(cl, a, a + URANS_WINDOW_S / 2)) / abs(m_cl)}
    out["urans_ok"] = int(out["CL_urans_std_pct"] <= URANS_OK_STD_PCT and abs(out["CL_urans_drift_pct"]) <= URANS_OK_DRIFT_PCT)
    return out


def quality(r: dict) -> str:
    if r.get("status") != "done" or "CL" not in r:
        return "-"
    if r.get("autostop") == "unsteady" or r["CL_amp_pct"] > 1:
        return "unsteady"
    return "steady" if r.get("autostop") in ("converged", "oscillating", "wander") else "slow"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", type=Path)
    ap.add_argument("campaign", type=Path)
    ap.add_argument("--rows", default=None)
    ap.add_argument("--level", default="L0")
    ap.add_argument("--np", type=int, default=6)
    a = ap.parse_args()
    plan = list(csv.DictReader(open(a.plan)))
    if a.rows:
        i0, i1 = map(int, a.rows.split("-"))
        plan = [p for p in plan if i0 <= int(p["idx"]) <= i1]
    rows = []
    for p in plan:
        d = a.campaign / f"{p['case_id']}_{a.level}_np{a.np}"
        r = {"idx": int(p["idx"]), "case_id": p["case_id"], **{k: float(p[k]) for k in INPUTS}, **load_case(d)}
        r["quality"] = quality(r)
        if r["quality"] == "unsteady":
            r.update(unsteady_label(d))
        r.update(urans_label(a.campaign.parent / f"{a.campaign.name}_urans" / f"{p['case_id']}_{a.level}_np24"))
        r["extras"] = int((d / "postProcessing/wingSurface").exists()) if r["status"] == "done" else None
        rep = d / "report3d.json"
        if rep.exists():
            r["s_per_iter"] = json.loads(rep.read_text()).get("solver", {}).get("s_per_iter_median")
        r["core_h"] = round(r["wall_h"] * a.np, 2) if r.get("wall_h") else None
        rows.append(r)
    cols = ["idx", "case_id", *INPUTS, "status", "quality", "rerun", "CL", "CD", "LD", "CL_amp_pct", "CD_amp_pct",
            "CL_drift_pct", "CL_std_pct", "CL_unc_pct", "label_window",
            "CL_urans", "CD_urans", "LD_urans", "CL_urans_std_pct", "CL_urans_drift_pct", "urans_T_s", "urans_ok", "autostop",
            "iterations", "s_per_iter", "wall_h", "core_h", "cells", "layers_wing_pct", "h_over_c", "pitch_deg", "extras"]
    with open(a.campaign / "ds_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    count = lambda key, v: sum(r.get(key) == v for r in rows)
    done = [r for r in rows if r["status"] == "done"]
    q = {k: count("quality", k) for k in ("steady", "slow", "unsteady")}
    lines = [f"# IFW dataset campaign {a.campaign.name} ({a.level}, np {a.np}), rows {plan[0]['idx']}-{plan[-1]['idx']}", "",
             f"- cases: {n}; done {len(done)}; status: " +
             ", ".join(f"{s} {count('status', s)}" for s in sorted({r['status'] for r in rows})),
             f"- quality of the done cases: steady {q['steady']}, slow {q['slow']}, unsteady {q['unsteady']}",
             f"- unsteady usable with flag (|drift| <= 3 %, std <= 4.5 %): "
             f"{sum(r['quality'] == 'unsteady' and not r.get('rerun') for r in rows)}; "
             f"to rerun after the dataset (rerun=1): {sum(bool(r.get('rerun')) for r in rows)} "
             f"({', '.join(str(r['idx']) for r in rows if r.get('rerun')) or 'none'})"]
    if done:
        its = [r["iterations"] for r in done if r.get("iterations")]
        ch = [r["core_h"] for r in done if r.get("core_h")]
        spi = [r["s_per_iter"] for r in done if r.get("s_per_iter")]
        cl = [r["CL"] for r in done if "CL" in r]
        lines += [f"- iterations: median {st.median(its):.0f}, max {max(its)}; reached the cap: {sum(i >= 3000 for i in its)}",
                  f"- s/iteration: median {st.median(spi):.2f}, min {min(spi):.2f}, max {max(spi):.2f}",
                  f"- cost per case: median {st.median(ch):.1f} core-h, mean {st.mean(ch):.1f}, total {sum(ch):.0f} core-h",
                  f"- projection to 1024 cases: {1024 * st.mean(ch):.0f} core-h",
                  f"- CL range {min(cl):.3f} .. {max(cl):.3f}, CD range "
                  f"{min(r['CD'] for r in done if 'CD' in r):.3f} .. {max(r['CD'] for r in done if 'CD' in r):.3f}"]
        bad = [r for r in rows if r["quality"] in ("unsteady", "slow") or r["status"] != "done"]
        if bad:
            lines += ["", "## Cases not steady or not done", "",
                      "| case | status | quality | rerun | CL | amp % | unc % | " + " | ".join(INPUTS) + " |",
                      "|---" * (7 + len(INPUTS)) + "|"]
            for r in bad:
                cl_s = f"{r['CL']:.3f}" if "CL" in r else "-"
                amp_s = f"{r['CL_amp_pct']:.2f}" if "CL_amp_pct" in r else "-"
                unc_s = f"{r['CL_unc_pct']:.1f}" if "CL_unc_pct" in r else "-"
                lines.append(f"| {r['case_id']} | {r['status']} | {r['quality']} | {r.get('rerun', '')} | {cl_s} | "
                             f"{amp_s} | {unc_s} | " +
                             " | ".join(f"{r[k]:g}" for k in INPUTS) + " |")
    (a.campaign / "ds_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
