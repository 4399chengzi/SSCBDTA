"""Compute paired group-level inference (paired.py) and same-GPU R2.5 efficiency stats."""
import json
import statistics
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, r"e:\SSCBDTA\05_TCBB-2026-09-0847_大修_20261218\04_实验与证据\SSCBDTA_Run\supplement")
from paired import compare

jobs_dir = Path(r"e:\SSCBDTA\05_TCBB-2026-09-0847_大修_20261218\04_实验与证据\SSCBDTA_Run\supplement\results\jobs")
base_dir = Path(r"e:\SSCBDTA\05_TCBB-2026-09-0847_大修_20261218\04_实验与证据\Colab_Baselines_Results")
splits_dir = Path(r"e:\SSCBDTA\05_TCBB-2026-09-0847_大修_20261218\04_实验与证据\SSCBDTA_Run\supplement\results\splits")


def find_test_csv(d: Path):
    fin = json.loads((d / "final.json").read_text(encoding="utf-8"))
    ep = fin.get("best_epoch", fin.get("epoch"))
    p = d / f"test_{ep}.csv"
    assert p.exists(), f"Missing {p}"
    return p, fin


def holm(pvals):
    m = len(pvals)
    idx = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, (m - rank) * pvals[i])
        running = max(running, val)
        adj[i] = running
    return adj.tolist()


def main():
    baseline_results = []
    for ds in ("DAVIS", "KIBA"):
        for axis in ("drug", "target"):
            m_csv, m_fin = find_test_csv(jobs_dir / f"{ds}_{axis}_full_s2")
            idx_npz = splits_dir / f"{ds}_{axis}" / "indices.npz"
            for bname in ("graphdta", "mrbdta"):
                b_csv, b_fin = find_test_csv(base_dir / f"{bname}_{ds}_{axis}_s2")
                res = compare(m_csv, b_csv, idx_npz)
                res.update(
                    dataset=ds,
                    axis=axis,
                    baseline=bname,
                    sscbdta_mse=m_fin["mse"],
                    baseline_mse=b_fin["mse"],
                )
                baseline_results.append(res)

    for r, ap in zip(baseline_results, holm([x["sign_flip_p"] for x in baseline_results])):
        r["holm_p"] = ap

    print("=== 8/8 BASELINE PAIRED CONTRASTS (SSCBDTA - Baseline; negative favors SSCBDTA) ===")
    for r in baseline_results:
        lo, hi = r["bootstrap95"]
        print(
            f"{r['dataset']:5s} {r['axis']:6s} vs {r['baseline']:8s} | g={r['groups']:3d} | "
            f"dMSE={r['macro_mse_difference']:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
            f"p={r['sign_flip_p']:.5f} | holm={r['holm_p']:.5f} | wilc={r['wilcoxon_p']:.5f}"
        )

    control_results = []
    for ds in ("DAVIS", "KIBA"):
        m_csv, m_fin = find_test_csv(jobs_dir / f"{ds}_drug_full_s2")
        idx_npz = splits_dir / f"{ds}_drug" / "indices.npz"
        for var in ("conv", "project", "gate", "char", "short", "half_bpe"):
            vdir = jobs_dir / f"{ds}_drug_{var}_s2"
            if not (vdir / "final.json").exists():
                continue
            v_csv, v_fin = find_test_csv(vdir)
            res = compare(m_csv, v_csv, idx_npz)
            res.update(dataset=ds, variant=var, sscbdta_mse=m_fin["mse"], variant_mse=v_fin["mse"])
            control_results.append(res)

    if len(control_results) == 12:
        for r, ap in zip(control_results, holm([x["sign_flip_p"] for x in control_results])):
            r["holm_p"] = ap

    print(f"\n=== {len(control_results)}/12 CONTROL CONTRASTS (SSCBDTA full - Variant; negative favors full) ===")
    for r in control_results:
        lo, hi = r["bootstrap95"]
        hp = f"{r['holm_p']:.5f}" if "holm_p" in r else "pending"
        print(
            f"{r['dataset']:5s} full vs {r['variant']:8s} | g={r['groups']:3d} | "
            f"dMSE={r['macro_mse_difference']:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
            f"p={r['sign_flip_p']:.5f} | holm={hp} | wilc={r['wilcoxon_p']:.5f}"
        )

    eff = {}
    print("\n=== R2.5 SAME-GPU (RTX 5060 Ti) EFFICIENCY STATS ===")
    for name in ("DAVIS_drug_full_s2", "DAVIS_drug_conv_s2", "KIBA_drug_full_s2", "KIBA_drug_conv_s2"):
        vfile = jobs_dir / name / "validation.jsonl"
        rows = [json.loads(x) for x in vfile.read_text(encoding="utf-8").splitlines() if x.strip().endswith("}")]
        t_all = [r["train_seconds"] for r in rows]
        t_post1 = [r["train_seconds"] for r in rows if r["epoch"] > 1]
        alloc = max(r["allocated_GiB"] for r in rows)
        resv = max(r["reserved_GiB"] for r in rows)
        fin = (jobs_dir / name / "final.json").exists()
        eff[name] = dict(
            finished=fin,
            epochs=len(rows),
            median_train_sec_post1=statistics.median(t_post1) if t_post1 else None,
            total_train_sec=sum(t_all),
            peak_allocated_GiB=alloc,
            peak_reserved_GiB=resv,
        )
        print(
            f"{name:20s} | done={str(fin):5s} | ep={len(rows):2d} | "
            f"med_post1={eff[name]['median_train_sec_post1']:.1f}s | "
            f"total_train={eff[name]['total_train_sec']:.1f}s | "
            f"alloc={alloc:.2f} GiB | resv={resv:.2f} GiB"
        )

    out_path = Path(r"e:\SSCBDTA\05_TCBB-2026-09-0847_大修_20261218\04_实验与证据\paired_and_efficiency_summary.json")
    out_path.write_text(
        json.dumps(dict(baselines=baseline_results, controls=control_results, efficiency=eff), indent=2),
        encoding="utf-8",
    )
    print("\nSaved summary to", out_path)


if __name__ == "__main__":
    main()
