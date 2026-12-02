"""Generate paper/numbers_v2.tex: every number the revised manuscript states in
running text, as LaTeX macros, from the code and the result CSVs.

    python scripts/render_numbers_v2.py

The manuscript uses the macros (\\csfrLamLone, ...) instead of typed numbers.
tests/test_numbers_v2.py regenerates the file and fails if the committed copy
is stale, so a number in the paper cannot drift from its source. Result-derived
macros are emitted only when their CSV exists; until then the macro expands to
a visible placeholder.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from csfr_objective import HF_CUTOFF  # noqa: E402
from csfr_solver import SolverConfig  # noqa: E402
from sensitivity import RecordConfig  # noqa: E402

OUT = ROOT / "paper" / "numbers_v2.tex"
PLACEHOLDER = r"\textbf{[pending]}"


def _count(n: int) -> str:
    """A count for the text, thousands separated by a thin space: 20000 -> 20\\,000."""
    return f"{n:,}".replace(",", "\\,")


def _sci(x: float, digits: int = 0) -> str:
    """Math-mode scientific notation: _sci(1e-6) -> 10^{-6};
    _sci(5e-12) -> 5\\times 10^{-12}; _sci(1.07e-3, 1) -> 1.1\\times 10^{-3}."""
    m, e = f"{x:.{digits}e}".split("e")
    e = int(e)
    return f"10^{{{e}}}" if m == "1" else f"{m}\\times 10^{{{e}}}"


def config_macros() -> dict[str, str]:
    s, r = SolverConfig(), RecordConfig()
    return {
        "csfrLamLone": f"{s.lam_l1:g}", "csfrLamTV": f"{s.lam_tv:g}", "csfrLamFC": f"{s.lam_fc:g}",
        "csfrEps": f"{s.eps:g}", "csfrHFcut": f"{HF_CUTOFF:g}",
        "csfrTol": _sci(s.tol), "csfrMaxIter": _count(s.max_iter),
        "csfrCheckEvery": f"{s.check_every}",
        "recCGrtol": _sci(r.cg_rtol), "recCGmax": _count(r.cg_max_iter),
        "recBoundMargin": _sci(r.bound_margin),
        "recSupport": _sci(r.support_rel), "recTopK": f"{r.top_k}", "recRefTol": _sci(r.ref_tol),
    }


CALIB = ROOT / "results" / "solver_calibration"


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _pending(*names: str) -> dict[str, str]:
    """Macros whose source result does not exist yet: a visible placeholder, so
    the manuscript compiles and the gap shows in the PDF."""
    return dict.fromkeys(names, PLACEHOLDER)


def _cell(name: str) -> str:
    return name.replace("_", "~")


def calibration_macros() -> dict[str, str]:
    """From the committed calibration of the stopping rule. These files are part
    of the release, so a missing one is an error, not a pending result."""
    rows = _rows(CALIB / "tolerance.csv")
    tol = SolverConfig().tol
    at = [r for r in rows if float(r["tol"]) == tol]
    nxt = min(float(r["tol"]) for r in rows if float(r["tol"]) > tol)
    fail = [r for r in rows if float(r["tol"]) == nxt and float(r["max_err_p99"]) >= 0.01]
    lb = _rows(CALIB / "lbfgsb.csv")
    init = _rows(CALIB / "init.csv")
    # the rejected projected-step rule, at the threshold it was proposed with
    rej = next(r for r in _rows(CALIB / "projected_step_rule_rejected.csv")
               if r["cell"] == "CF3_L5" and float(r["tol"]) == 0.01)
    ref = next(r for r in rows if r["cell"] == "CF3_L5" and float(r["tol"]) == tol)
    return {
        "calibPctlErrMax": _sci(max(float(r["max_err_p99"]) for r in at), 1),
        "calibPsnrDiffMax": _sci(max(float(r["psnr_abs_diff_max"]) for r in at), 1),
        "calibNcells": str(len(at)), "calibNpatches": str(int(at[0]["n"])),
        "calibCells": ", ".join(_cell(r["cell"]) for r in at),
        "calibCapped": str(sum(int(r["n_capped"]) for r in rows)),
        "calibItersMin": str(min(int(r["iters_median"]) for r in at)),
        "calibItersMax": str(max(int(r["iters_median"]) for r in at)),
        "calibGridLoose": _sci(max(float(r["tol"]) for r in rows)),
        "calibGridTight": _sci(min(float(r["tol"]) for r in rows)),
        "calibNextTol": _sci(nxt),
        "calibNextFailCells": ", ".join(_cell(r["cell"]) for r in fail),
        "calibLbfgsbN": str(int(lb[0]["n"])),
        "calibLbfgsbMaxDiff": _sci(max(float(r["max_abs_diff_max"]) for r in lb), 1),
        "calibInitTol": _sci(float(init[0]["tol"])),
        "calibInitMaxDiff": _sci(max(float(r["max_abs_diff_max"]) for r in init), 1),
        "calibRejStepThresh": _sci(float(rej["tol"])),
        "calibRejStepPsnr": f"{float(rej['psnr_hole']):.2f}",
        "calibRejRefPsnr": f"{float(ref['psnr_hole_ref']):.2f}",
    }


CORPORA = {"Dfrws": "patches", "Gov": "patches_govdocs1_v2", "Kodak": "patches_kodak"}


def corpus_macros() -> dict[str, str]:
    """Size and clustering of the three patch corpora, from the committed
    per-patch source-image labels."""
    out = {}
    for tag, stem in CORPORA.items():
        labels = np.load(ROOT / "data" / f"{stem}_cluster.npy")
        _, counts = np.unique(labels, return_counts=True)
        share = np.sort(counts)[::-1] / len(labels)
        out[f"corpus{tag}N"] = str(len(labels))
        out[f"corpus{tag}Images"] = str(len(counts))
        out[f"corpus{tag}MaxShare"] = f"{100 * share[0]:.1f}"
        out[f"corpus{tag}TopTwoShare"] = f"{100 * share[:2].sum():.0f}"
    return out


SWEEPS = ("sweep_v2_govdocs1", "sweep_v2_dfrws", "sweep_v2_kodak")
FLOOR = "zero_fill"


def method_macros() -> dict[str, str]:
    """Counts of the compared methods, from the primary sweep's configuration:
    every configured baseline except the zero-fill floor, CSFR's TV-only arm
    (also a baseline), and the external method."""
    import yaml
    cfg = yaml.safe_load((ROOT / "configs" / "sweep_v2_govdocs1.yaml").read_text(encoding="utf-8"))
    classical = [b for b in cfg["baselines"] if b != FLOOR] + [v for v in cfg["csfr_variants"] if v != "csfr"]
    return {"methodsClassical": str(len(classical)),
            "methodsTotal": str(len(classical) + len(cfg["external"])),
            "methodsAblation": str(len(cfg["ablation_variants"]) + len(cfg["csfr_variants"]) - 1),
            "sweepSeeds": str(len(cfg["seeds"])),
            "sweepAblationSeeds": ", ".join(str(s) for s in cfg["ablation_seeds"])}


def stats_macros() -> dict[str, str]:
    """From the analysis plan the statistics script writes before computing; and
    the significance level at which the tables star a Holm-adjusted p
    (render_tables_v2.ALPHA), so that the text and the tables use one value."""
    alpha = {"statsAlpha": f"{_tables().ALPHA:g}"}
    p = ROOT / "results" / "sweep_v2_govdocs1" / "stats" / "analysis_plan.json"
    if not p.exists():
        return {**_pending("statsBoot"), **alpha}
    n = int(json.loads(p.read_text(encoding="utf-8"))["bootstrap_resamples"])
    return {"statsBoot": _count(n), **alpha}


def environment_macros() -> dict[str, str]:
    """The software environment of the round-2 sweeps, from their recorded
    run_metadata.json. Every sweep present must agree, because the paper states
    one environment."""
    envs = []
    for s in SWEEPS:
        p = ROOT / "results" / s / "run_metadata.json"
        if p.exists():
            e = json.loads(p.read_text(encoding="utf-8"))["environment"]
            envs.append((s, {k: e[k] for k in ("python", "torch", "opencv", "cpu_count_physical")}))
    if not envs:
        return _pending("envPython", "envTorch", "envOpencv", "envCores")
    first = envs[0][1]
    for s, e in envs[1:]:
        if e != first:
            raise ValueError(f"{s} ran in a different environment: {e} vs {first}")
    return {"envPython": first["python"], "envTorch": first["torch"].replace("+", "{+}"),
            "envOpencv": first["opencv"], "envCores": str(first["cpu_count_physical"])}


def fidelity_macros() -> dict[str, str]:
    """Perturbation sizes the fidelity campaign actually used (E6)."""
    p = ROOT / "results" / "sensitivity_fidelity" / "fidelity.csv"
    if not p.exists():
        return _pending("recDeltaMin", "recDeltaMax")
    deltas = sorted({float(r["delta"]) for r in _rows(p)})
    return {"recDeltaMin": f"{deltas[0]:g}", "recDeltaMax": f"{deltas[-1]:g}"}


REC_NAMES = ("recNQueries", "recSrfPooled", "recSrfSmallDelta", "recSrfLargeDelta", "recSrfCellMin",
             "recSrfCellMax", "recErrMedMin", "recErrMedMax", "recNearN", "recNearFail", "recNearSrf",
             "recNearErrMax", "recFarN", "recFarErrMax", "recRatioLow", "recRatioHigh", "recRatioLowPTen",
             "recRatioLowPNinety", "recRatioHighPTen", "recRatioHighPNinety")
SRF_MAX_ERR = 0.10     # Section IV-B: SRF is the fraction of queries with e(1) <= 0.10
SRF_DELTA = 1.0


def record_fidelity_macros(p: Path = ROOT / "results" / "sensitivity_fidelity" / "fidelity.csv",
                           summary: Path = ROOT / "results" / "sensitivity_fidelity" / "summary.csv"
                           ) -> dict[str, str]:
    """How accurate the record is, where it is least accurate, and why
    (Section VI-D), at the operational tolerance, against the reference re-solve:

      the number of column queries; SRF pooled over them at delta 1 and at the
      smallest and largest delta (percent); the range of SRF and of the median
      relative error over the cells at delta 1 (Table FIDELITY); for queries at
      distance 1 from the hole (Near) and farther (Far): their number, the
      failures and SRF (Near), and the largest error at delta 1 (percent); and
      the median, 10th and 90th percentile over queries of e(1)/e(delta_min)
      and e(delta_max)/e(1). An error that is the second-order remainder of an
      exact derivative grows in proportion to delta, so these ratios are near
      1/delta_min and delta_max; an inexact derivative leaves an error that does
      not vanish with delta, and ratios near one.

    The text states, and the macros are refused unless: every query agrees in
    sign on the largest entries at delta 1; every query farther than distance 1
    meets the SRF criterion; and the operational re-solve gives the SRF of the
    reference in every cell."""
    if not (p.exists() and summary.exists()):
        return _pending(*REC_NAMES)
    tol = SolverConfig().tol
    rows = [r for r in _rows(p) if float(r["tol"]) == tol]
    deltas = sorted({float(r["delta"]) for r in rows})
    lo, hi = deltas[0], deltas[-1]
    err: dict[tuple, dict[float, float]] = {}
    dist: dict[tuple, int] = {}
    for r in rows:
        q = (r["cell"], r["seed"], r["patch"], r["query_pixel"])
        err.setdefault(q, {})[float(r["delta"])] = float(r["rel_l2_error_ref"])
        dist[q] = int(r["query_distance"])
        if float(r["delta"]) == SRF_DELTA and float(r["sign_agreement_topk"]) < 1:
            raise ValueError(f"query {q} does not agree in sign on the largest entries")
    if any(set(e) != set(deltas) for e in err.values()):
        raise ValueError("a query was not measured at every delta")
    qs = sorted(err)
    e = {d: np.array([err[q][d] for q in qs]) for d in deltas}
    near = np.array([dist[q] == 1 for q in qs])
    ok = e[SRF_DELTA] <= SRF_MAX_ERR
    if not ok[~near].all():
        raise ValueError("a query farther than distance 1 from the hole fails the SRF criterion")
    cells = [r for r in _rows(summary) if float(r["delta"]) == SRF_DELTA and float(r["tol"]) == tol]
    if len(cells) != len(FAMILY_WORDS) * len(LEVELS):
        raise ValueError(f"{summary.name}: {len(cells)} cells at delta {SRF_DELTA:g}")
    if any(float(r["srf_op"]) != float(r["srf_ref"]) for r in cells):
        raise ValueError("the operational re-solve gives a different SRF from the reference in a cell")
    low, high = e[SRF_DELTA] / e[lo], e[hi] / e[SRF_DELTA]
    srf = lambda d: f"{100 * np.mean(e[d] <= SRF_MAX_ERR):.1f}"            # noqa: E731
    pct = _tables().pct
    q2 = lambda x: f"{x:.2f}"                                                 # noqa: E731
    return dict(zip(REC_NAMES, (
        str(len(qs)), srf(SRF_DELTA), srf(lo), srf(hi),
        f"{100 * min(float(r['srf_ref']) for r in cells):.1f}",
        f"{100 * max(float(r['srf_ref']) for r in cells):.1f}",
        pct(min(float(r["rel_err_median_ref"]) for r in cells)),
        pct(max(float(r["rel_err_median_ref"]) for r in cells)),
        str(int(near.sum())), str(int((~ok & near).sum())), f"{100 * ok[near].mean():.1f}",
        pct(e[SRF_DELTA][near].max(), 2), str(int((~near).sum())), pct(e[SRF_DELTA][~near].max(), 2),
        q2(np.median(low)), q2(np.median(high)), q2(np.percentile(low, 10)), q2(np.percentile(low, 90)),
        q2(np.percentile(high, 10)), q2(np.percentile(high, 90)))))


RECCMP_NAMES = ("recCsfrSupportMinShare", "recCsfrReachMin", "recCsfrReachMax", "recCmpSupportMax",
                "recCmpReachMax", "recLinZeroScatter", "recLinFdMaxDiff", "recPdeZeroOne", "recPdeZeroFour",
                "recPdeFdDiffMed", "recPdeFdDiffBothMin", "recPdeFdDiffBothMax")
PDE_METHODS = ("inpaint_telea", "inpaint_ns")


def record_comparison_macros(p: Path = ROOT / "results" / "sensitivity_fidelity" / "records_compare.csv",
                             fid: Path = ROOT / "results" / "sensitivity_fidelity" / "fidelity.csv"
                             ) -> dict[str, str]:
    """How the records of CSFR and of the comparison methods differ for the same
    queries (Section VI-E; Table RECORDS_CMP uses the same rows):

      CsfrSupportMinShare  the smallest share (percent) of the free hole
                           pixels (fidelity.csv n_free) on which a CSFR column
                           is non-zero
      CsfrReach            the range over family groups of the median
                           |w|-weighted distance of the CSFR column from the query
      CmpSupportMax, CmpReachMax   the largest median support and distance of
                           any other record kind in any group, over its
                           non-zero records
      LinZeroScatter       percent of CF1-CF2 queries whose exact linear record
                           is zero
      LinFdMaxDiff         the largest relative difference between the linear
                           one-grey-level finite difference and the exact record
      PdeZeroOne, PdeZeroFour   percent of Telea and Navier-Stokes queries,
                           pooled, whose finite-difference record at delta 1, 4
                           is zero
      PdeFdDiffMed         the median of ||FD1 - FD4|| / ||FD4|| over those
                           queries whose FD4 is not zero
      PdeFdDiffBoth        per method, the median of the same where both are
                           non-zero: the smaller and larger of the two

    The text states, and the macros are refused unless: every CSFR column is
    non-zero, and the exact linear record is zero for every CF3-CF4 query."""
    if not (p.exists() and fid.exists()):
        return _pending(*RECCMP_NAMES)
    tables = _tables()
    rows = _rows(p)
    tol = SolverConfig().tol
    key = lambda r: (r["cell"], str(r["patch"]), r["query_pixel"])            # noqa: E731
    n_free = {key(r): int(r["n_free"]) for r in _rows(fid)
              if float(r["delta"]) == SRF_DELTA and float(r["tol"]) == tol}
    groups = [fams for _, fams in tables.RECORD_GROUPS]
    every = tuple(f for fams in groups for f in fams)

    def nonzero(rs: list[dict]) -> list[dict]:
        return [r for r in rs if float(r["l1_norm"]) > 0]

    def med(rs: list[dict], k: str) -> float:
        return float(np.median([float(r[k]) for r in rs]))

    csfr = tables.record_rows(rows, "csfr", "implicit_function", every)
    if any(int(r["support"]) == 0 for r in csfr):
        raise ValueError("a CSFR column is zero")
    share = min(int(r["support"]) / n_free[key(r)] for r in csfr)
    reach = [med(tables.record_rows(rows, "csfr", "implicit_function", fams), "mean_distance") for fams in groups]
    others = [nonzero(tables.record_rows(rows, m, rec, fams))
              for m, rec, _ in tables.RECORD_KINDS if m != "csfr" for fams in groups]
    others = [rs for rs in others if rs]
    lin = {fams: tables.record_rows(rows, "bilinear", "exact_barycentric", fams) for fams in groups}
    if nonzero(lin[groups[1]]):
        raise ValueError(f"an exact linear record is not zero under {'/'.join(groups[1])}")
    lin_fd = [float(r["fd_vs_exact_rel_l2"]) for r in rows
              if r["method"] == "bilinear" and r.get("fd_vs_exact_rel_l2", "") not in ("", "nan")]

    def fd(m: str, delta: int) -> list[dict]:
        return tables.record_rows(rows, m, f"finite_difference_delta{delta}", every)

    one = [r for m in PDE_METHODS for r in fd(m, 1)]
    four = [r for m in PDE_METHODS for r in fd(m, 4)]
    diff_four = [float(r["fd_rel_diff_delta1_vs_4"]) for r in nonzero(four)]
    both = []
    for m in PDE_METHODS:
        nz_one = {key(r) for r in nonzero(fd(m, 1))}
        both.append(float(np.median([float(r["fd_rel_diff_delta1_vs_4"]) for r in nonzero(fd(m, 4))
                                     if key(r) in nz_one])))
    zero = lambda rs: f"{100 * (1 - len(nonzero(rs)) / len(rs)):.0f}"        # noqa: E731
    return dict(zip(RECCMP_NAMES, (
        f"{100 * share:.1f}", f"{min(reach):.1f}", f"{max(reach):.1f}",
        f"{max(med(rs, 'support') for rs in others):.0f}", f"{max(med(rs, 'mean_distance') for rs in others):.1f}",
        zero(lin[groups[0]]), _sci(max(lin_fd), 1), zero(one), zero(four),
        f"{float(np.median(diff_four)):.2f}", f"{min(both):.2f}", f"{max(both):.2f}")))


def bu_macros() -> dict[str, str]:
    """The Bounded-Unknown decision rule and outcome thresholds, from the
    evaluation script that applies them (fixed before the data were seen)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_bu", ROOT / "scripts" / "run_bu_evaluation.py")
    bu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bu)
    low, high = sorted(bu.THRESHOLDS)
    return {"buPooledMin": f"{bu.RULE['pooled_auroc_min']:.2f}",
            "buWithinMin": f"{bu.RULE['within_cell_auroc_min']:.2f}",
            "buWithinShare": f"{100 * bu.RULE['within_cell_fraction_min']:.0f}",
            "buThreshLow": f"{low:g}", "buThreshHigh": f"{high:g}"}


FALLBACK_METHODS = ("dictlearn", "criminisi")


def fallback_macros(p: Path = ROOT / "results" / "baseline_fallbacks" / "fallbacks.csv",
                    cfg_path: Path = ROOT / "configs" / "sweep_v2_govdocs1.yaml") -> dict[str, str]:
    """Fallback rates on the primary corpus (scripts/baseline_fallbacks.py).
    Pending until the sweep is complete: every configured cell, for both
    methods, at every seed."""
    import yaml
    names = ("fallbackDictCFoneMin", "fallbackDictCFoneMax", "fallbackExemplarCFoneLfive")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    rows = [r for r in _rows(p) if r["sweep"] == SWEEPS[0]] if p.exists() else []
    complete = {(r["family"], r["level"], r["method"]) for r in rows if int(r["n_seeds"]) == len(cfg["seeds"])}
    if not {(f, lv, m) for f in cfg["families"] for lv in cfg["levels"] for m in FALLBACK_METHODS} <= complete:
        return _pending(*names)
    dl = [100 * float(r["frac_fallback"]) for r in rows if r["method"] == "dictlearn" and r["family"] == "CF1"]
    ex = next(r for r in rows if r["method"] == "criminisi" and (r["family"], r["level"]) == ("CF1", "L5"))
    return dict(zip(names, (f"{min(dl):.1f}", f"{max(dl):.1f}", f"{100 * float(ex['frac_fallback']):.1f}")))


SHIFTMAP_REPLICATE_SWEEPS = ("sweep_v2_govdocs1", "sweep_v2_dfrws")


def shiftmap_macros(d: Path = ROOT / "results" / "shiftmap_replicates") -> dict[str, str]:
    """Run-to-run variation of shift-map across fresh interpreters
    (scripts/shiftmap_replicates.py): the realisations per cell, the largest
    share of a cell's patches that differ, and the largest range of a cell mean,
    over every cell of the primary and the forensic corpus. Pending until both
    corpora have been measured."""
    names = ("shiftmapRealisations", "shiftmapDifferMax", "shiftmapCellRangeMax")
    paths = [d / f"{s}.csv" for s in SHIFTMAP_REPLICATE_SWEEPS]
    if not all(p.exists() for p in paths):
        return _pending(*names)
    rows = [r for p in paths for r in _rows(p)]
    realisations = {int(r["n_realisations"]) for r in rows}
    if len(realisations) != 1:
        raise ValueError(f"shift-map replicates differ in realisations per cell: {sorted(realisations)}")
    return dict(zip(names, (str(realisations.pop()),
                            f"{100 * max(float(r['frac_patches_differ']) for r in rows):.0f}",
                            f"{max(float(r['cell_mean_range']) for r in rows):.2f}")))


def dictlearn_cap_macros(d: Path = ROOT / "results" / "dictlearn_inner_cap") -> dict[str, str]:
    """What the inner coordinate-descent cap of the dictionary-learning baseline
    does to its output on the primary corpus (scripts/dictlearn_inner_cap.py):
    the factor of the reference cap, the cells and patches measured, and the
    largest change of a cell mean and of a single patch."""
    names = ("dictlearnCapFactor", "dictlearnCapCells", "dictlearnCapPatches",
             "dictlearnCapMaxCellShift", "dictlearnCapMaxPatchShift")
    p = d / f"{SWEEPS[0]}.csv"
    if not p.exists():
        return _pending(*names)
    rows = _rows(p)
    if not all(r["matches_sweep"] == "True" for r in rows):
        raise ValueError(f"{p}: the released cap did not reproduce the sweep's output")
    factors = {int(r["cap_reference"]) // int(r["cap_released"]) for r in rows}
    patches = {int(r["n_patches"]) for r in rows}
    if len(factors) != 1 or len(patches) != 1:
        raise ValueError(f"{p}: cells differ in reference factor or patches: {factors}, {patches}")
    return dict(zip(names, (str(factors.pop()), str(len(rows)), str(patches.pop()),
                            f"{max(abs(float(r['diff_mean'])) for r in rows):.2f}",
                            f"{max(float(r['diff_abs_max']) for r in rows):.1f}")))


def coherence_macros() -> dict[str, str]:
    p = ROOT / "results/oracle_diagnostic/coherence.json"
    if not p.exists():
        return _pending("oracleCoherence", "oracleCoherenceScaled")
    c = json.loads(p.read_text(encoding="utf-8"))
    return {"oracleCoherence": f"{c['mutual_coherence']:.4f}",
            "oracleCoherenceScaled": f"{c['sqrt_N_times_mu']:.2f}"}


R1_BASELINE_NAMES = {"zero_fill": "zero-fill", "bilinear": "bilinear", "inpaint_telea": "Telea",
                     "inpaint_ns": "Navier-Stokes", "dictlearn": "dictionary learning"}


def r1_hole_whole_macros(d: Path = ROOT / "results" / "r1_hole_vs_whole") -> dict[str, str]:
    """Round-1 paired PSNR differences, CSFR minus each baseline, under
    whole-patch and hole-only scoring (scripts/r1_hole_vs_whole.py; for the
    response to Reviewer 4, comment 4): the comparisons, how many had a patch at
    the cap, the largest change, the largest change not due to the cap, the
    largest departure of any method from exactly reproduced observed pixels, and
    the comparison with the largest change. Raises when a sentence the response
    builds on these would be false: a patch without a hole was dropped, or the
    largest change is not the baseline reaching the cap on patches where CSFR
    does not, each moving the difference by 10 log10(N/|hole|)."""
    names = ("rOneComparisons", "rOneBaselines", "rOneCells", "rOneSeeds", "rOneCappedComparisons",
             "rOneChangeMax", "rOneRestMax", "rOneShiftResidualMax",
             "rOneWorstFamily", "rOneWorstLevel", "rOneWorstBaseline", "rOneWorstCapped", "rOneWorstMove",
             "rOneWorstHolePixels", "rOnePixels", "rOneWorstWhole", "rOneWorstHole")
    cmp_path, res_path = d / "comparisons.csv", d / "shift_residual.csv"
    if not (cmp_path.exists() and res_path.exists()):
        return _pending(*names)
    rows = _rows(cmp_path)
    if any(r["n_whole"] != r["n_hole"] for r in rows):
        raise ValueError(f"{cmp_path}: a comparison dropped patches without a hole")
    w = max(rows, key=lambda r: abs(float(r["change"])))
    holes, n_pix = int(w["hole_pixels_min"]), int(w["n_pixels"])
    shift = 10 * np.log10(n_pix / holes)
    # negative: CSFR's score moves by the shift and the baseline's does not, so
    # the baseline is the method at the cap
    if w["hole_pixels_max"] != w["hole_pixels_min"] or abs(float(w["capped_mean_move"]) + shift) > 1e-3:
        raise ValueError(f"{cmp_path}: the largest change is not the baseline at the cap moving by the shift")
    residual = max(float(r["max_abs_residual_db"]) for r in _rows(res_path))
    return dict(zip(names, (
        str(len(rows)), str(len({r["baseline"] for r in rows})),
        str(len({(r["family"], r["level"]) for r in rows})), str(len({r["seed"] for r in rows})),
        str(sum(float(r["cap_part"]) != 0 for r in rows)),
        f"{max(abs(float(r['change'])) for r in rows):.2f}",
        _sci(max(abs(float(r["rest_part"])) for r in rows)), _sci(residual, 1),
        w["family"], w["level"], R1_BASELINE_NAMES[w["baseline"]], w["n_capped"],
        f"{abs(float(w['capped_mean_move'])):.2f}", str(holes), str(n_pix),
        f"{float(w['whole_diff']):+.2f}", f"{float(w['hole_diff']):+.2f}")))


def _tables():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_tables_v2", ROOT / "scripts" / "render_tables_v2.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FAMILY_WORDS = {"CF1": "CFone", "CF2": "CFtwo", "CF3": "CFthree", "CF4": "CFfour"}
LEVELS = ("L1", "L2", "L3", "L4", "L5")
COMPARISON_SWEEPS = {"Gov": "sweep_v2_govdocs1", "Dfrws": "sweep_v2_dfrws", "Kodak": "sweep_v2_kodak"}
PROSE_NAMES = {"csfr_tv_only": "the TV-only arm", "bilinear": "linear interpolation", "inpaint_telea": "Telea",
               "inpaint_ns": "Navier--Stokes", "dictlearn": "dictionary learning", "biharmonic": "biharmonic",
               "guleryuz": "block-DCT thresholding", "fsr": "FSR", "shiftmap": "shift-map",
               "criminisi": "exemplar inpainting"}
FAMILY_FIELDS = ("RankMin", "RankMax", "NFirst", "Strongest", "BehindMin", "BehindMax", "NBehindSig",
                 "AheadMax", "NAheadSig", "LamaBehindMax", "LamaAheadMax", "NLamaBehindSig", "NLamaAheadSig",
                 "LedMin", "LedMax", "CapfreeNAhead", "LevelTrend")
CORPUS_FIELDS = ("NMethods", "NFirst", "GmsdNFirst", "GmsdRankMin", "CapfreeNFirst", "CapfreeNewStrongest",
                 "CapfreeNSignFlip")


def _prose_list(names: list[str]) -> str:
    return _tables().prose_list(names)


def level_trend(xs: list[float]) -> str:
    """'rises' if every step from one level to the next increases xs, 'falls'
    if every step decreases it, else 'mixed'."""
    steps = [b - a for a, b in zip(xs, xs[1:])]
    return "rises" if all(s > 0 for s in steps) else "falls" if all(s < 0 for s in steps) else "mixed"


def comparison_names(prefix: str) -> list[str]:
    return ([f"q{prefix}{w}{f}" for w in FAMILY_WORDS.values() for f in FAMILY_FIELDS]
            + [f"q{prefix}{f}" for f in CORPUS_FIELDS])


def comparison_macros(prefix: str, sweep: Path) -> dict[str, str]:
    """The comparison of CSFR with the strongest classical method of each cell
    and with LaMa (results/<sweep>/stats/paired_tests.csv, hole PSNR unless
    named; the same reading as Table PAIRED_V2, via render_tables_v2.cell_comparison).
    Per family over the five levels: CSFR's rank range among itself and the
    classical methods; levels where it ranks first; the strongest methods in
    order of first appearance; the smallest and largest deficit where a method
    is ahead (dB, magnitudes) and the levels where its source-image interval
    lies below zero; the largest lead where CSFR is ahead and the levels whose
    interval lies above zero; the same against LaMa; the range of the share of
    source images in which CSFR has the higher mean (percent); the levels at
    which CSFR is ahead of the same strongest method on the cap-free patches;
    and LevelTrend, how CSFR's difference to the strongest method moves from L1
    to L5: "rises" (towards CSFR) or "falls" at every step, else "mixed". Per corpus: the classical
    method count, the cells CSFR ranks first on hole PSNR and on GMSD, its best
    GMSD rank, and the cells whose strongest method or difference sign changes
    on the cap-free patches. An empty range prints a dash."""
    names = comparison_names(prefix)
    p = sweep / "stats" / "paired_tests.csv"
    if not p.exists():
        return _pending(*names)
    t = _tables()
    rows = _rows(p)
    out: dict[str, str] = {}
    dash = "--"
    fmt = lambda xs, f: f"{f(xs):.2f}" if xs else dash  # noqa: E731
    n_methods = set()
    for fam, word in FAMILY_WORDS.items():
        cs = [t.cell_comparison(rows, fam, lv, "psnr_hole", sweep.name) for lv in LEVELS]
        n_methods |= {c["n"] for c in cs}
        diffs = [float(c["best"]["diff_mean"]) for c in cs]
        lo = [float(c["best"]["ci_cluster_lo"]) for c in cs]
        hi = [float(c["best"]["ci_cluster_hi"]) for c in cs]
        ext = [c["ext"] for c in cs]
        if any(e is None for e in ext):
            raise ValueError(f"{sweep.name} {fam}: LaMa is not scored at every level")
        ld = [float(e["diff_mean"]) for e in ext]
        strongest = list(dict.fromkeys(PROSE_NAMES[c["best"]["method"]] for c in cs))
        vals = {"RankMin": str(min(c["rank"] for c in cs)), "RankMax": str(max(c["rank"] for c in cs)),
                "NFirst": str(sum(c["rank"] == 1 for c in cs)), "Strongest": _prose_list(strongest),
                "BehindMin": fmt([-d for d in diffs if d < 0], min),
                "BehindMax": fmt([-d for d in diffs if d < 0], max),
                "NBehindSig": str(sum(h < 0 for h in hi)),
                "AheadMax": fmt([d for d in diffs if d > 0], max),
                "NAheadSig": str(sum(x > 0 for x in lo)),
                "LedMin": f"{100 * min(float(c['best']['frac_images_csfr_leads']) for c in cs):.0f}",
                "LedMax": f"{100 * max(float(c['best']['frac_images_csfr_leads']) for c in cs):.0f}",
                "CapfreeNAhead": str(sum(float(c["best"]["diff_mean_capfree"]) > 0 for c in cs
                                         if c["best"].get("diff_mean_capfree", "") != "")),
                "LamaBehindMax": fmt([-d for d in ld if d < 0], max),
                "LamaAheadMax": fmt([d for d in ld if d > 0], max),
                "NLamaBehindSig": str(sum(float(e["ci_cluster_hi"]) < 0 for e in ext)),
                "NLamaAheadSig": str(sum(float(e["ci_cluster_lo"]) > 0 for e in ext)),
                "LevelTrend": level_trend(diffs)}
        out.update({f"q{prefix}{word}{k}": v for k, v in vals.items()})
    if len(n_methods) != 1:
        raise ValueError(f"{sweep.name}: cells compare different numbers of methods: {sorted(n_methods)}")
    cells = [(f, lv) for f in FAMILY_WORDS for lv in LEVELS]
    psnr = [t.cell_comparison(rows, f, lv, "psnr_hole", sweep.name) for f, lv in cells]
    gmsd = [t.cell_comparison(rows, f, lv, "gmsd_hole", sweep.name) for f, lv in cells]
    capfree = [c["best"] for c in psnr if c["best"].get("diff_mean_capfree", "") != ""]
    new_strongest = first_capfree = 0    # on the cap-free patches: a different strongest method; CSFR first
    for (f, lv), c in zip(cells, psnr):
        cf = [r for r in rows if (r["family"], r["level"], r["metric"]) == (f, lv, "psnr_hole")
              and r["method"] != t.EXTERNAL and r.get("diff_mean_capfree", "") != ""]
        if cf:
            new_strongest += min(cf, key=lambda r: float(r["diff_mean_capfree"]))["method"] != c["best"]["method"]
            first_capfree += all(float(r["diff_mean_capfree"]) > 0 for r in cf)
    out.update({f"q{prefix}NMethods": str(n_methods.pop()),
                f"q{prefix}NFirst": str(sum(c["rank"] == 1 for c in psnr)),
                f"q{prefix}GmsdNFirst": str(sum(c["rank"] == 1 for c in gmsd)),
                f"q{prefix}GmsdRankMin": str(min(c["rank"] for c in gmsd)),
                f"q{prefix}CapfreeNFirst": str(first_capfree),
                f"q{prefix}CapfreeNewStrongest": str(new_strongest),
                f"q{prefix}CapfreeNSignFlip": str(sum((float(b["diff_mean"]) > 0) != (float(b["diff_mean_capfree"]) > 0)
                                                     for b in capfree))})
    return out


MECH_NAMES = ("mechContigCappedMin", "mechContigCappedMax", "mechContigCapPartMin", "mechContigCapPartMax",
              "mechContigRestMin", "mechContigRestMax", "mechContigFlatShare", "mechContigBiasMin",
              "mechContigBiasMax", "mechContigWithinShare", "mechContigCsfrPsnrMin", "mechContigCsfrPsnrMax",
              "mechContigTvExactShare", "mechDfrwsContigCappedMax")
CONTIGUOUS = ("CF3", "CF4")


def mechanism_macros(d: Path = ROOT / "results" / "cap_mechanism") -> dict[str, str]:
    """Where the contiguous-loss deficit on the primary corpus comes from
    (scripts/cap_mechanism.py, GovDocs1, every CF3 and CF4 cell): the range of
    patches the strongest method reconstructs to the cap; the range of their
    part of the difference (dB, magnitudes) and of the rest; the share of the
    capped patch-runs whose true hole is flat; per cell, the median signed error
    of CSFR's fill of those flat holes (grey levels, magnitudes); the share of
    flat capped runs CSFR fills within one grey level; the range of the
    per-cell median of CSFR's hole PSNR on the capped runs; and the share of the
    flat capped runs that CSFR's TV-only arm also reproduces exactly. The text says that
    the capped patches account for the whole deficit, that CSFR is ahead on the
    rest, and that its flat fills are darker than the page, in every such cell:
    the macros are refused if any of these fails, and Kodak, said to have no
    capped patch in these families, must have none. For DFRWS 2006: the most
    patches the strongest method caps in one CF3 or CF4 cell."""
    gov, kodak, dfrws = (d / f"sweep_v2_{s}.csv" for s in ("govdocs1", "kodak", "dfrws"))
    if not (gov.exists() and kodak.exists() and dfrws.exists()):
        return _pending(*MECH_NAMES)
    rows = [r for r in _rows(gov) if r["family"] in CONTIGUOUS]
    if len(rows) != len(CONTIGUOUS) * len(LEVELS):
        raise ValueError(f"{gov.name}: {len(rows)} contiguous-loss cells, not {len(CONTIGUOUS) * len(LEVELS)}")
    cap = [float(r["capped_part"]) for r in rows]
    rest = [float(r["rest_part"]) for r in rows]
    if not all(c < 0 < x and c + x < 0 for c, x in zip(cap, rest)):
        raise ValueError("a contiguous-loss cell of GovDocs1 is not a deficit carried by its capped patches")
    bias = [float(r["csfr_flat_mean_err_median"]) for r in rows]
    if not all(b < 0 for b in bias):
        raise ValueError("a cell's flat fills are not darker than the page")
    if any(int(r["n_patches_capped"]) for r in _rows(kodak) if r["family"] in CONTIGUOUS):
        raise ValueError("Kodak has a capped patch under CF3 or CF4")
    runs = sum(int(r["n_runs_capped"]) for r in rows)
    flat = sum(int(r["n_runs_capped_flat"]) for r in rows)
    within = sum(int(r["n_runs_capped_flat_csfr_within_1"]) for r in rows)
    tv = sum(int(r["n_runs_capped_flat_tv_only_at_cap"]) for r in rows)
    capped = [int(r["n_patches_capped"]) for r in rows]
    psnr = [float(r["csfr_psnr_capped_median"]) for r in rows]
    return dict(zip(MECH_NAMES, (
        str(min(capped)), str(max(capped)), f"{-max(cap):.2f}", f"{-min(cap):.2f}",
        f"{min(rest):.2f}", f"{max(rest):.2f}", f"{100 * flat / runs:.0f}",
        f"{-max(bias):.2f}", f"{-min(bias):.2f}", f"{100 * within / flat:.0f}",
        f"{min(psnr):.0f}", f"{max(psnr):.0f}", f"{100 * tv / flat:.0f}",
        str(max(int(r["n_patches_capped"]) for r in _rows(dfrws) if r["family"] in CONTIGUOUS)))))


ABL_NAMES = ("ablNoTvMin", "ablNoTvMax", "ablTvNBehind", "ablTvBehindMax", "ablTvNAhead", "ablTvAheadMax",
             "ablTvBcFlatMin", "ablTvBcFlatMax", "ablTvBcRestMin", "ablTvBcRestMax", "ablTvBcAheadMin",
             "ablTvBcAheadMax", "ablTvBcFlatCapShare", "ablTvScatterBehindLevels", "ablTvScatterAheadLevels",
             "ablTvScatterAheadShareMax", "ablNoFcScatterBehindLevels", "ablNoFcScatterBehindMin",
             "ablNoFcScatterBehindMax", "ablNoFcScatterAheadShareMax", "ablNoFcScatterAheadLevels",
             "ablNoFcScatterAheadMax", "ablNoFcScatterNsLevels", "ablNoFcBcRestMaxAbs", "ablClipMaxAbs",
             "ablClipShare", "ablClipMaxExcess", "ablTvScatterTrend", "ablNoFcScatterTrend")
SCATTERED = ("CF1",)
BURST_CONTIGUOUS = ("CF2", "CF3", "CF4")


def level_span(levels: list[str]) -> str:
    """Prose for one run of consecutive levels: 'L5', 'L4 and L5', 'L1 to L3'."""
    idx = [LEVELS.index(lv) for lv in levels]
    if not idx or idx != list(range(idx[0], idx[0] + len(idx))):
        raise ValueError(f"levels {levels} are not one run of consecutive levels")
    if len(idx) == 1:
        return levels[0]
    return f"{levels[0]} and {levels[1]}" if len(idx) == 2 else f"{levels[0]} to {levels[-1]}"


def ablation_macros(mech: Path = ROOT / "results" / "ablation_mechanism" / "sweep_v2_govdocs1.csv",
                    ranges: Path = ROOT / "results" / "sweep_v2_govdocs1" / "stats" / "range_violations.csv"
                    ) -> dict[str, str]:
    """What each term of CSFR contributes on the primary corpus (Section VI-C;
    scripts/ablation_mechanism.py, CSFR minus the arm, hole PSNR, dB):

      NoTv      the DCT-only arm (no TV term): the range of the difference.
      Tv        the TV-only arm (no DCT or high-frequency term): cells behind and
                ahead with the largest gap; under CF2-CF4 (Bc) the part of the
                flat holes (magnitudes), the rest, the share of patches CSFR is
                ahead on, and the share of flat holes the arm reconstructs to
                the cap; under CF1 (Scatter) the levels where the arm is ahead
                and where CSFR is, and the largest share of patches CSFR is
                ahead on where the arm is ahead.
      NoFc      the arm without the high-frequency penalty: under CF1 the levels
                where it is significantly ahead (Holm p < ALPHA), its lead there
                and CSFR's largest patch share, the levels where CSFR is
                significantly ahead and by how much, and the levels where
                neither is; under CF2-CF4 the largest |rest part|.
      Clip      the arm without C3: the largest |difference| in any cell, and
                the range figure of Table ABLATION_V2.
      Trend     under CF1, how CSFR minus the TV-only arm and CSFR minus the arm
                without the penalty change from L1 to L5 (level_trend): 'rises'
                says the cost of the penalties shrinks at every step.

    The text states the following, and the macros are refused if any fails:
    removing TV lowers hole PSNR in every cell with Holm p < ALPHA; against the
    TV-only arm, under CF2-CF4 the flat holes favour the arm while CSFR is ahead
    on the other holes and in the median in every cell; CF1 has no flat hole,
    the arm is ahead (on most patches) at the lowest CF1 levels and CSFR at
    the others; without the penalty, the flat holes favour the arm in every
    CF2-CF4 cell; with C3 no imputed pixel leaves the range."""
    if not (mech.exists() and ranges.exists()):
        return _pending(*ABL_NAMES)
    alpha = _tables().ALPHA
    rows = _rows(mech)

    def arm(method: str, families: tuple[str, ...]) -> list[dict]:
        out = [r for r in rows if r["method"] == method and r["family"] in families]
        if len(out) != len(families) * len(LEVELS):
            raise ValueError(f"{mech.name}: {method} has {len(out)} cells in {families}")
        return out

    def col(rs: list[dict], key: str) -> list[float]:
        return [float(r[key]) for r in rs]

    every = SCATTERED + BURST_CONTIGUOUS
    no_tv = arm("csfr_dct_only", every)
    if not all(float(r["diff_mean"]) > 0 and float(r["p_holm"]) < alpha for r in no_tv):
        raise ValueError("a cell where removing TV does not lower hole PSNR significantly")

    tv, tv_bc, tv_sc = arm("csfr_tv_only", every), arm("csfr_tv_only", BURST_CONTIGUOUS), arm("csfr_tv_only", SCATTERED)
    if not all(float(r["flat_part"]) < 0 < float(r["rest_part"]) and float(r["diff_median"]) > 0 for r in tv_bc):
        raise ValueError("a CF2-CF4 cell where the flat holes do not favour the TV-only arm, or CSFR is not "
                         "ahead on the other holes and in the median")
    if any(int(r["n_flat"]) for r in tv_sc):
        raise ValueError("a CF1 cell with a flat hole")
    sc_behind = [r for r in tv_sc if float(r["diff_mean"]) < 0]
    sc_ahead = [r for r in tv_sc if float(r["diff_mean"]) > 0]
    if [r["level"] for r in sc_behind + sc_ahead] != list(LEVELS) or not sc_behind or not sc_ahead:
        raise ValueError("under CF1 the TV-only arm is not ahead at the lowest levels and CSFR at the rest")
    if max(col(sc_behind, "frac_patches_csfr_ahead")) >= 0.5:
        raise ValueError("a CF1 level where the TV-only arm is ahead in the mean but not on most patches")
    d_tv = col(tv, "diff_mean")
    flat_cap = sum(int(r["n_flat_arm_at_cap"]) for r in tv_bc) / sum(int(r["n_flat"]) for r in tv_bc)

    fc_bc, fc_sc = arm("csfr_no_fc", BURST_CONTIGUOUS), arm("csfr_no_fc", SCATTERED)
    if not all(float(r["flat_part"]) < 0 for r in fc_bc):
        raise ValueError("a CF2-CF4 cell where the flat holes do not favour the arm without the penalty")
    sig = [r for r in fc_sc if float(r["p_holm"]) < alpha]
    fc_behind = [r for r in sig if float(r["diff_mean"]) < 0]
    fc_ahead = [r for r in sig if float(r["diff_mean"]) > 0]
    fc_ns = [r for r in fc_sc if float(r["p_holm"]) >= alpha]

    clip = arm("csfr_no_clip", every)
    share, worst, kept_max = _tables().range_figures(_rows(ranges))
    if kept_max != 0:
        raise ValueError("an arm that keeps C3 has an imputed pixel outside the range")

    def lv(rs: list[dict]) -> str:
        return level_span([r["level"] for r in rs])

    fmt = "{:.2f}".format
    return dict(zip(ABL_NAMES, (
        fmt(min(col(no_tv, "diff_mean"))), fmt(max(col(no_tv, "diff_mean"))),
        str(sum(d < 0 for d in d_tv)), fmt(-min(d_tv)), str(sum(d > 0 for d in d_tv)), fmt(max(d_tv)),
        fmt(-max(col(tv_bc, "flat_part"))), fmt(-min(col(tv_bc, "flat_part"))),
        fmt(min(col(tv_bc, "rest_part"))), fmt(max(col(tv_bc, "rest_part"))),
        f"{100 * min(col(tv_bc, 'frac_patches_csfr_ahead')):.0f}",
        f"{100 * max(col(tv_bc, 'frac_patches_csfr_ahead')):.0f}", f"{100 * flat_cap:.0f}",
        lv(sc_behind), lv(sc_ahead), f"{100 * max(col(sc_behind, 'frac_patches_csfr_ahead')):.0f}",
        lv(fc_behind), fmt(-max(col(fc_behind, "diff_mean"))), fmt(-min(col(fc_behind, "diff_mean"))),
        f"{100 * max(col(fc_behind, 'frac_patches_csfr_ahead')):.0f}", lv(fc_ahead),
        fmt(max(col(fc_ahead, "diff_mean"))), lv(fc_ns),
        fmt(max(abs(x) for x in col(fc_bc, "rest_part"))),
        fmt(max(abs(x) for x in col(clip, "diff_mean"))), f"{share:.2f}", f"{worst:.1f}",
        level_trend(col(tv_sc, "diff_mean")), level_trend(col(fc_sc, "diff_mean")))))


ORACLE_NAMES = ("oracleKappa", "oracleSparseErrMin", "oracleSparseErrMax", "oracleScatterCondMax",
                "oracleScatterPsnrMin", "oracleScatterPsnrMax", "oracleBurstCondFirstMin",
                "oracleBurstCondFirstMax", "oracleBurstCondLastMin", "oracleBurstCondLastMax",
                "oracleBurstAboveLastMin", "oracleBurstAboveLastMax", "oracleContigIllLevel",
                "oracleContigRankMin")
ORACLE_CORPORA = ("govdocs1_v2", "dfrws2006")
ORACLE_ILL = 1e4                  # "the median condition number exceeds 10^4"


def oracle_macros(path: Path = ROOT / "results" / "oracle_diagnostic" / "oracle.csv") -> dict[str, str]:
    """What the observed pixels can determine (Section VI-F; scripts/run_oracle_diagnostic.py),
    over the primary and the forensic corpus:

      Kappa, SparseErr   the support size and the range of the median relative
                         error of the best Kappa-term DCT approximation
      Scatter            CF1: the largest median condition number and the range of
                         the median oracle hole PSNR
      Burst              CF2: the range over corpora of the median condition number
                         at L1 and at L5, and of the share of patches above 10^3 at L5
      ContigIllLevel     the lowest level from which every CF3 and CF4 cell of both
                         corpora has a median condition number above ORACLE_ILL and
                         a negative median oracle hole PSNR
      ContigRankMin      the smallest share of rank-deficient patches at L5 (CF3, CF4)

    The text states the following, and the macros are refused if any fails: no
    CF1 patch has a condition number above 10^3; under CF2 the median condition
    number rises at every level on each corpus; under CF3-CF4 the two criteria of
    ContigIllLevel start at the same level and hold at every level above it."""
    rows = _rows(path) if path.exists() else []
    by = {(r["corpus"], r["family"], r["level"]): r for r in rows}
    if any((c, f, lv) not in by for c in ORACLE_CORPORA for f in FAMILY_WORDS for lv in LEVELS):
        return _pending(*ORACLE_NAMES)

    def get(fams: tuple[str, ...], levels: tuple[str, ...], key: str) -> list[float]:
        return [float(by[c, f, lv][key]) for c in ORACLE_CORPORA for f in fams for lv in levels]

    if max(get(("CF1",), LEVELS, "frac_cond_above_1e3")) > 0:
        raise ValueError("a CF1 patch with a condition number above 10^3")
    for c in ORACLE_CORPORA:
        if level_trend([float(by[c, "CF2", lv]["cond_median"]) for lv in LEVELS]) != "rises":
            raise ValueError(f"{c}: the CF2 median condition number does not rise at every level")

    def first_level(ok) -> str | None:
        for i, lv in enumerate(LEVELS):
            if all(ok(by[c, f, x]) for c in ORACLE_CORPORA for f in ("CF3", "CF4") for x in LEVELS[i:]):
                return lv
        return None

    ill = first_level(lambda r: float(r["cond_median"]) > ORACLE_ILL)
    neg = first_level(lambda r: float(r["oracle_psnr_hole_median"]) < 0)
    if ill is None or ill != neg:
        raise ValueError(f"under CF3-CF4 the conditioning fails from {ill} but the oracle fit from {neg}")
    kappa = {r["kappa"] for r in rows}
    if len(kappa) != 1:
        raise ValueError(f"{path.name}: more than one support size {sorted(kappa)}")
    err = [float(by[c, "CF1", "L1"]["sparse_approx_rel_err_median"]) for c in ORACLE_CORPORA]
    first, last = get(("CF2",), ("L1",), "cond_median"), get(("CF2",), ("L5",), "cond_median")
    above = get(("CF2",), ("L5",), "frac_cond_above_1e3")
    fmt_cond = "{:.0f}".format
    return dict(zip(ORACLE_NAMES, (
        kappa.pop(), f"{100 * min(err):.1f}", f"{100 * max(err):.1f}",
        f"{max(get(('CF1',), LEVELS, 'cond_median')):.2f}",
        f"{min(get(('CF1',), LEVELS, 'oracle_psnr_hole_median')):.1f}",
        f"{max(get(('CF1',), LEVELS, 'oracle_psnr_hole_median')):.1f}",
        f"{min(first):.1f}", f"{max(first):.1f}", fmt_cond(min(last)), fmt_cond(max(last)),
        f"{100 * min(above):.0f}", f"{100 * max(above):.0f}", ill,
        f"{100 * min(get(('CF3', 'CF4'), ('L5',), 'frac_rank_deficient')):.0f}")))


BU_RESULT_NAMES = ("buNCells", "buFailLow", "buFailHigh", "buBuPooledLow", "buBuPooledHigh",
                   "buDistPooledLow", "buDistPooledHigh", "buFracPooledLow", "buFracPooledHigh",
                   "buWithinMax", "buEceMax", "buLogitAurocLow", "buLogitAurocHigh")


def bu_result_macros(d: Path = ROOT / "results" / "bu_evaluation") -> dict[str, str]:
    """What the pre-specified Bounded-Unknown rule found (Section VI-K;
    scripts/run_bu_evaluation.py): the cells, the share of reconstructions below
    each outcome threshold, the pooled AUROC of each predictor at each threshold,
    the largest AUROC within any cell, and the largest expected calibration error
    and the AUROC at each threshold of the cross-validated logistic model of the
    three statistics.

    The text states the following, and the macros are refused if any fails: the
    rule is met at neither threshold; no predictor reaches the within-cell
    minimum in any cell; every CF3 and CF4 cell has a within-cell AUROC of
    exactly one half (its masks are identical); the logistic model's AUROC
    equals that of the best single statistic to two decimals."""
    auroc, decision = d / "auroc.csv", d / "decision.json"
    if not (auroc.exists() and decision.exists()):
        return _pending(*BU_RESULT_NAMES)
    rows = _rows(auroc)
    dec = json.loads(decision.read_text(encoding="utf-8"))["by_threshold"]
    if any(v["keep_as_contribution"] for v in dec.values()):
        raise ValueError("the Bounded-Unknown rule is met at a threshold")
    within_min = bu_macros()["buWithinMin"]
    cells = [r for r in rows if r["scope"] == "cell" and r["auroc"] != ""]
    if max(float(r["auroc"]) for r in cells) >= float(within_min):
        raise ValueError("a cell where a predictor reaches the within-cell minimum")
    if any(float(r["auroc"]) != 0.5 for r in cells if r["group"].split(":")[1][:3] in ("CF3", "CF4")):
        raise ValueError("a CF3 or CF4 cell whose masks separate the patches")
    n_cells = {v["cells_with_outcome_variance"] for v in dec.values()}
    if len(n_cells) != 1:
        raise ValueError(f"the thresholds have different numbers of cells: {sorted(n_cells)}")
    low, high = sorted({float(r["threshold_db"]) for r in rows})
    pooled = {(float(r["threshold_db"]), r["predictor"]): r for r in rows if r["scope"] == "pooled"}

    def auc(t: float, p: str) -> str:
        return f"{float(pooled[t, p]['auroc']):.2f}"

    def logit(t: float) -> str:
        model = f"{dec[f'{t:g}dB']['logistic_cv_auroc']:.2f}"
        best = max(float(pooled[t, p]["auroc"]) for p in ("isolated_missing_frac", "mean_hole_distance", "hole_frac"))
        if model != f"{best:.2f}":
            raise ValueError(f"{t:g} dB: the logistic model's AUROC {model} differs from the best statistic's {best:.2f}")
        return model

    def fail(t: float) -> str:
        r = pooled[t, "hole_frac"]
        return f"{100 * int(r['n_fail']) / int(r['n']):.0f}"

    return dict(zip(BU_RESULT_NAMES, (
        str(n_cells.pop()), fail(low), fail(high),
        auc(low, "isolated_missing_frac"), auc(high, "isolated_missing_frac"),
        auc(low, "mean_hole_distance"), auc(high, "mean_hole_distance"),
        auc(low, "hole_frac"), auc(high, "hole_frac"),
        f"{max(float(r['auroc']) for r in cells):.2f}",
        f"{max(v['logistic_cv_ece_10bins'] for v in dec.values()):.3f}", logit(low), logit(high))))


CONVERGENCE_NAMES = ("convNSolves", "convItersMin", "convItersMax", "convGovItersMax", "convArmNSolves",
                     "convArmNCapped", "convTvNSolves", "convTvItersMax", "convArmCappedGapMax",
                     "convArmCappedGapRatio")
PRIMARY_SWEEP = "sweep_v2_govdocs1"


def convergence_macros(results: Path = ROOT / "results") -> dict[str, str]:
    """Convergence of the CSFR sweeps (Sections VI-A, VI-C and the Discussion;
    Table S-convergence), from the summary.csv of each sweep in SWEEPS and the
    certificates of the patch-solves that did not converge:

      NSolves, Iters     CSFR: patch-solves over the three sweeps; the range over
                         cells and corpora of the median iteration count
      GovItersMax        CSFR: the largest median iteration count of a primary cell
      ArmNSolves         patch-solves of the ablation arms (rows of kind csfr other
                         than CSFR), and ArmNCapped of them not converged
      TvNSolves          patch-solves of the TV-only arm on the primary corpus, and
                         TvItersMax its largest median iteration count of a cell
      ArmCappedGap*      the largest gap of a capped patch-solve, and its ratio to
                         the default tolerance

    The text says that every CSFR patch-solve met the certificate, that every
    capped one belongs to the TV-only arm on the primary corpus and reached the
    iteration cap, and that the TV-only arm needs more iterations than CSFR there;
    the macros are refused if any of these fails, or if nothing was capped."""
    sweeps = [results / s for s in SWEEPS]
    if not all((d / "summary.csv").exists() for d in sweeps):
        return _pending(*CONVERGENCE_NAMES)
    rows = [(d, r) for d in sweeps for r in _rows(d / "summary.csv") if r["kind"] == "csfr"]

    def n(r: dict, key: str) -> int:
        return int(float(r[key]))

    csfr = [(d, r) for d, r in rows if r["method"] == "csfr"]
    arms = [(d, r) for d, r in rows if r["method"] != "csfr"]
    if any(n(r, "n_converged") != n(r, "n_patches") for _, r in csfr):
        raise ValueError("a CSFR patch-solve did not meet the certificate")
    capped = [(d, r) for d, r in arms if n(r, "n_converged") != n(r, "n_patches")]
    if not capped:
        raise ValueError("no ablation-arm patch-solve was capped: the text says some were")
    if {(d.name, r["method"]) for d, r in capped} != {(PRIMARY_SWEEP, "csfr_tv_only")}:
        raise ValueError(f"capped patch-solves outside the primary TV-only arm: {[(d.name, r['method']) for d, r in capped]}")
    cap, tol = SolverConfig().max_iter, SolverConfig().tol
    gaps = []
    for d, r in capped:
        for cert in sorted((d / f"{r['family']}_{r['level']}").glob(f"seed*/certificate_{r['method']}.json")):
            c = json.loads(cert.read_text(encoding="utf-8"))
            for it, ok, g in zip(c["iterations"], c["converged"], c["gap"]):
                if not ok:
                    if it != cap:
                        raise ValueError(f"{cert}: a patch-solve not converged before the cap ({it} < {cap})")
                    gaps.append(g)
    if len(gaps) != sum(n(r, "n_patches") - n(r, "n_converged") for _, r in capped):
        raise ValueError("the certificates do not account for every capped patch-solve")
    iters = [float(r["iters_median"]) for _, r in csfr]
    gov = [float(r["iters_median"]) for d, r in csfr if d.name == PRIMARY_SWEEP]
    tv = [(n(r, "n_patches"), float(r["iters_median"])) for d, r in arms
          if d.name == PRIMARY_SWEEP and r["method"] == "csfr_tv_only"]
    if max(i for _, i in tv) <= max(gov):
        raise ValueError("the TV-only arm does not need more iterations than CSFR on the primary corpus")
    return dict(zip(CONVERGENCE_NAMES, (
        _count(sum(n(r, "n_patches") for _, r in csfr)), f"{min(iters):.0f}", f"{max(iters):.0f}", f"{max(gov):.0f}",
        _count(sum(n(r, "n_patches") for _, r in arms)), str(len(gaps)), _count(sum(k for k, _ in tv)),
        f"{max(i for _, i in tv):.0f}", _sci(max(gaps), 1), f"{max(gaps) / tol:.1f}")))


MASKERR_NAMES = ("maskErodeFnMax", "maskErodeCsfrMax", "maskErodeAnyMax", "maskDilateFpMin", "maskDilateFpMax",
                 "maskDilateCsfrMin", "maskDilateCsfrMax", "maskDilateCsfrOverFloorMax", "maskDilateGulMin",
                 "maskDilateGulMax", "maskFlipCsfrMin", "maskFlipCsfrMax", "maskCFoneDilateAllObs",
                 "maskCFoneDilateFpLfive", "maskCFoneDilateOverFloorMax", "maskCFoneErodeFnLthree",
                 "maskCFoneErodeNoneLfive", "maskCFoneFlipCsfrMin", "maskCFoneFlipCsfrMax", "maskCFoneFlipOtherMin",
                 "maskCFoneFlipOtherMax")


def maskerr_macros(d: Path = ROOT / "results" / "mask_robustness") -> dict[str, str]:
    """The mask-error experiment (Section VI-H; Table MASKERR), from the same
    reading as the table (render_tables_v2.maskerr_results: robustness.csv and
    geometry.csv). A loss is minus the change in hole PSNR against the true mask;
    "over floor" is a wrong-mask hole PSNR minus that of the zero-filled input.
    Methods that return the floor with the true mask (linear interpolation under
    CF3) are left out of every comparison, as in the table.

    Burst and contiguous loss (CF2, CF3):
      ErodeFnMax          the largest share of the observed pixels an erosion marks missing (%)
      ErodeCsfrMax, ErodeAnyMax   the largest loss under erosion, of CSFR and of any method
      DilateFp            the share of the hole a one-pixel dilation marks observed (%)
      DilateCsfr          CSFR's loss under a one-pixel dilation
      DilateCsfrOverFloorMax      CSFR over the floor under any dilation
      DilateGul           block-DCT thresholding's loss under a one-pixel dilation
      FlipCsfr            CSFR's loss when one percent of the pixels are flipped
    Scattered loss (CF1):
      DilateAllObs        L3 patches whose whole hole a one-pixel dilation marks observed
      DilateFpLfive       the share of the L5 hole a one-pixel dilation marks observed (%)
      DilateOverFloorMax  any method over the floor under any dilation
      ErodeFnLthree       the share of the L3 observed pixels a one-pixel erosion marks missing (%)
      ErodeNoneLfive      L5 patches a one-pixel erosion leaves with no observed pixel
      FlipCsfr, FlipOther the loss of CSFR and of the other methods at one percent flipped

    The text states the following, and the macros are refused if any fails: every
    false positive carries 0; after every dilation each observed pixel next to the
    remaining hole is a false positive; under CF2 and CF3 every method loses more
    from a one-pixel dilation than from a two-pixel erosion in every cell, and
    block-DCT thresholding loses least under every dilation; a two-pixel erosion
    leaves no L5 patch of CF1 with an observed pixel."""
    t = _tables()
    res = t.maskerr_results(d)
    if res is None:
        return _pending(*MASKERR_NAMES)
    by, geo, cells = res["by"], res["geo"], res["cells"]
    methods = [k for k, _ in res["methods"]]
    structured = [c for c in cells if not c.startswith("CF1_")]
    if sorted(c for c in cells if c.startswith("CF1_")) != ["CF1_L3", "CF1_L5"]:
        raise ValueError(f"the text describes CF1 at L3 and L5, the experiment has {sorted(cells)}")

    def loss(c: str, p: str, k: str) -> float:
        return -float(by[c, p, k]["degradation_mean"])

    def over_floor(c: str, p: str, k: str) -> float:
        return float(by[c, p, k]["psnr_hole_mean"]) - float(geo[c, "exact"]["zero_fill_psnr_hole"])

    def compared(c: str) -> list[str]:
        return [k for k in methods if (c, k) not in res["at_floor"]]

    erodes = [p for p in res["perts"] if p.startswith("erode")]
    dilates = [p for p in res["perts"] if p.startswith("dilate")]
    if (erodes[-1], dilates[0]) != ("erode2", "dilate1") or "flip1pct" not in res["perts"]:
        raise ValueError(f"the text names erosion by two pixels, dilation by one and a one percent flip: {res['perts']}")
    fp_vals = [float(g["fp_value_max"]) for g in geo.values() if g["fp_value_max"] not in ("", "nan")]
    if not fp_vals or max(fp_vals) != 0.0:
        raise ValueError("a false positive does not carry the value 0")
    borders = [float(geo[c, p]["border_fp_share"]) for c in cells for p in dilates
               if geo[c, p]["border_fp_share"] not in ("", "nan")]
    if not borders or min(borders) != 1.0:
        raise ValueError("after a dilation an observed pixel next to the remaining hole is truly observed")
    for c in structured:
        if any(loss(c, "dilate1", k) <= loss(c, "erode2", k) for k in compared(c)):
            raise ValueError(f"{c}: a method loses less from a one-pixel dilation than from a two-pixel erosion")
        for p in dilates:
            if min(compared(c), key=lambda k: loss(c, p, k)) != "guleryuz":
                raise ValueError(f"{c} {p}: block-DCT thresholding does not lose least")
    n_patches = int(geo["CF1_L5", "erode2"]["n"])
    if int(geo["CF1_L5", "erode2"]["n_none_observed"]) != n_patches:
        raise ValueError("a two-pixel erosion of CF1 L5 leaves an observed pixel")
    others = [loss(c, "flip1pct", k) for c in ("CF1_L3", "CF1_L5") for k in compared(c) if k != "csfr"]
    return dict(zip(MASKERR_NAMES, (
        f"{100 * max(float(geo[c, p]['fn_share_of_observed']) for c in structured for p in erodes):.0f}",
        f"{max(loss(c, p, 'csfr') for c in structured for p in erodes):.1f}",
        f"{max(loss(c, p, k) for c in structured for p in erodes for k in compared(c)):.1f}",
        f"{100 * min(float(geo[c, 'dilate1']['fp_share_of_hole']) for c in structured):.1f}",
        f"{100 * max(float(geo[c, 'dilate1']['fp_share_of_hole']) for c in structured):.0f}",
        f"{min(loss(c, 'dilate1', 'csfr') for c in structured):.1f}",
        f"{max(loss(c, 'dilate1', 'csfr') for c in structured):.1f}",
        f"{max(over_floor(c, p, 'csfr') for c in structured for p in dilates):.2f}",
        f"{min(loss(c, 'dilate1', 'guleryuz') for c in structured):.1f}",
        f"{max(loss(c, 'dilate1', 'guleryuz') for c in structured):.1f}",
        f"{min(loss(c, 'flip1pct', 'csfr') for c in structured):.1f}",
        f"{max(loss(c, 'flip1pct', 'csfr') for c in structured):.1f}",
        str(int(geo["CF1_L3", "dilate1"]["n_hole_all_observed"])),
        f"{100 * float(geo['CF1_L5', 'dilate1']['fp_share_of_hole']):.1f}",
        f"{max(over_floor(c, p, k) for c in ('CF1_L3', 'CF1_L5') for p in dilates for k in compared(c)):.2f}",
        f"{100 * float(geo['CF1_L3', 'erode1']['fn_share_of_observed']):.1f}",
        str(int(geo["CF1_L5", "erode1"]["n_none_observed"])),
        f"{min(loss(c, 'flip1pct', 'csfr') for c in ('CF1_L3', 'CF1_L5')):.1f}",
        f"{max(loss(c, 'flip1pct', 'csfr') for c in ('CF1_L3', 'CF1_L5')):.1f}",
        f"{min(others):.1f}", f"{max(others):.1f}")))


JPEG_NAMES = ("jpegNGov", "jpegNMikus", "jpegRepeats", "jpegNCases", "jpegNVisible", "jpegMaxSide",
              "jpegOracleThresh", "jpegMarginRows", "jpegPsnrMin", "jpegPsnrMax", "jpegHoleTrunc", "jpegHoleOver",
              "jpegHoleFlip", "jpegOracleTruncClass", "jpegOracleOverClass", "jpegOracleFlipBehind",
              "jpegOracleFlipP", "jpegOracleLamaMin", "jpegOracleLamaMax", "jpegTruncTv", "jpegTruncTvAheadMax",
              "jpegDecTruncCover", "jpegDecTruncFn", "jpegDecTruncCost", "jpegDecOverFp", "jpegDecOverCost", "jpegDecFlipNone",
              "jpegVisFlip", "jpegDecFlipCover", "jpegOffCoverMin", "jpegOffFlipMissing", "jpegOffCostTrunc",
              "jpegOffCostOver", "jpegOffCostFlip", "jpegImpClassMin", "jpegImpClassMax", "jpegImpLamaMin",
              "jpegImpLamaMax", "jpegFlipDecLama", "jpegFlipDecN")
JPEG_CORPORA = ("govdocs1", "nick_mikus_dftt")


def _at_least(x: float, digits: int) -> str:
    """x rounded down: the text says "at least" the printed value."""
    import math
    return f"{math.floor(x * 10 ** digits + 1e-9) / 10 ** digits:.{digits}f}"


def _at_most(x: float, digits: int) -> str:
    """x rounded up: the text says "at most" the printed value."""
    import math
    return f"{math.ceil(x * 10 ** digits - 1e-9) / 10 ** digits:.{digits}f}"


def _wilcoxon_p(diff: np.ndarray) -> float:
    """As run_jpeg_corruption.summarise tests a paired difference."""
    from scipy import stats
    return 1.0 if diff.size == 0 or np.allclose(diff, 0) else float(stats.wilcoxon(diff).pvalue)


def jpeg_macros(d: Path = ROOT / "results" / "jpeg_corruption",
                cfg_path: Path = ROOT / "configs" / "jpeg_corruption.yaml") -> dict[str, str]:
    """The byte-corrupted JPEG files (Section VI-H; Table JPEG), from the run's
    summary.csv (the table's source), masks_quality.csv and per_image.csv. They
    are pending while the table is (render_tables_v2.jpeg: every corruption and
    mask scored with LaMa). Mask shares are over the cases with visible damage,
    as in the table; a paired difference is over the cases both of its arms
    compare (the mask marks something missing and leaves something observed).

    Protocol: GovDocs1 and Mikus files, seeds per corruption, corrupted files and
    those with visible damage; the crop side and the offset margin (config) and
    the oracle's block threshold (jpeg_corruption.oracle_mask).
      PsnrMin, PsnrMax     the range of the table's hole PSNRs (CSFR, best classical, LaMa)
      Hole<kind>           the median share of the pixels the oracle marks lost (%)
      Oracle*              CSFR's mean differences with the oracle mask: to the best
                           classical method under truncation and an overwritten run,
                           behind block-DCT thresholding after a flipped byte (and its
                           Wilcoxon p), to LaMa (range over corruptions)
      TruncTv, TruncTvAheadMax   TV-only minus CSFR under truncation, the same mean with
                           every mask, and the largest share of cases it is ahead on (%)
      Dec*, Off*           the decoder and offset masks: coverage of the oracle loss,
                           false-positive and (DecTruncFn) false-negative shares (%, means;
                           a share of all pixels, as in mask_errors), the damaged flipped-byte cases
                           the decoder mask marks nothing missing in, the offset mask's
                           median missing share after a flipped byte, and CSFR's paired
                           loss against the oracle mask on the same cases
      ImpClass, ImpLama    CSFR minus the best classical method over the decoder and
                           offset cells; minus LaMa over those cells except the decoder
                           mask after a flipped byte (FlipDecLama: how far behind, over
                           FlipDecN cases)

    The text states the following, and the macros are refused if any fails: every
    solve of CSFR and of its TV-only arm met the certificate; Pillow decoded every
    file; with the oracle mask CSFR is ahead of the best
    classical method under truncation and an overwritten run, behind block-DCT
    thresholding after a flipped byte, and ahead of LaMa under every corruption;
    under truncation the TV-only arm is ahead in the mean and behind in the median
    with every mask, by the same mean to two decimals; the decoder mask's cost under
    truncation is not significant, and every other mask cost is a loss; the offset
    mask marks intact pixels missing under every corruption; with the
    decoder and offset masks CSFR's difference to the best classical method is
    significant under truncation only, where CSFR is ahead; CSFR is behind LaMa only
    with the decoder mask after a flipped byte, and ahead of it significantly in
    the other cells except after a flipped byte."""
    t = _tables()
    if t.jpeg(d) is None or not (d / "per_image.csv").exists():
        return _pending(*JPEG_NAMES)
    import inspect

    import yaml
    from jpeg_corruption import oracle_mask
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    kinds = [k for k, _ in t.JPEG_KINDS]
    conds = [c for c, _ in t.JPEG_CONDITIONS]
    imperfect = ("decoder", "offset")
    if kinds != ["truncate", "overwrite", "flip"] or conds != ["oracle", *imperfect]:
        raise ValueError(f"the text describes truncation, overwritten runs and flipped bytes with the oracle, "
                         f"decoder and offset masks: {kinds} {conds}")
    by = {(r["kind"], r["condition"], r["method"]): r for r in _rows(d / "summary.csv")}
    mq, rows = _rows(d / "masks_quality.csv"), _rows(d / "per_image.csv")
    oracle = [r for r in mq if r["condition"] == "oracle"]
    damaged = {k: {r["case"] for r in oracle if r["kind"] == k and r["visible_damage"] == "True"} for k in kinds}

    def shares(k: str, c: str, col: str) -> np.ndarray:
        return 100 * np.array([float(r[col]) for r in mq
                               if r["kind"] == k and r["condition"] == c and r["case"] in damaged[k]])

    psnr = {(r["case"], r["condition"], r["method"]): float(r["psnr_hole"]) for r in rows
            if r["status"] == "done" and r["nothing_to_fill"] != "True" and r["nothing_observed"] != "True"}

    def paired(k: str, a: tuple[str, str], b: tuple[str, str]) -> np.ndarray:
        both = [c for c in sorted(damaged[k]) if (c, *a) in psnr and (c, *b) in psnr]
        return np.array([psnr[(c, *a)] - psnr[(c, *b)] for c in both])

    def vs(k: str, c: str, other: str) -> tuple[float, float]:
        r = by[k, c, "csfr"]
        return float(r[f"diff_psnr_hole_vs_{other}"]), float(r[f"p_wilcoxon_vs_{other}"])

    files = {r["file"]: r["corpus"] for r in mq}
    if set(files.values()) != set(JPEG_CORPORA):
        raise ValueError(f"the text names GovDocs1 and the Mikus images: {sorted(set(files.values()))}")
    repeats = len({r["repeat"] for r in mq})
    n_cases = len({r["case"] for r in oracle})
    if n_cases != len(files) * len(kinds) * repeats:
        raise ValueError(f"{n_cases} corrupted files, not {len(files)} x {len(kinds)} x {repeats}")
    solved = [r for r in rows if r["method"] in ("csfr", "csfr_tv_only") and r["nothing_to_fill"] != "True"]
    if not solved or any(r["converged"] != "True" for r in solved):
        raise ValueError("a CSFR solve did not meet the certificate")
    if any(r["decoder_used"] != "pil" for r in mq):
        raise ValueError("the text names Pillow as the decoder of every file")

    ora = {k: vs(k, "oracle", "best_classical") for k in kinds}
    if by["flip", "oracle", "csfr"]["vs_best_classical"] != "guleryuz":
        raise ValueError("after a flipped byte the strongest classical method is not block-DCT thresholding")
    if not (ora["truncate"][0] > 0 < ora["overwrite"][0] and ora["flip"][0] < 0):
        raise ValueError("with the oracle mask CSFR is not ahead under truncation and an overwritten run "
                         "and behind after a flipped byte")
    ora_lama = [vs(k, "oracle", "lama")[0] for k in kinds]
    if min(ora_lama) <= 0:
        raise ValueError("with the oracle mask CSFR is not ahead of LaMa under every corruption")
    tv = [paired("truncate", (c, "csfr_tv_only"), (c, "csfr")) for c in conds]
    if any(not (x.mean() > 0 > np.median(x)) for x in tv):
        raise ValueError("under truncation the TV-only arm is not ahead in the mean and behind in the median "
                         "with every mask")
    if len({f"{x.mean():.2f}" for x in tv}) != 1:
        raise ValueError("under truncation the TV-only arm's lead in the mean differs between the masks")
    cost = {(k, c): -paired(k, (c, "csfr"), ("oracle", "csfr")) for k in kinds for c in imperfect}
    if _wilcoxon_p(cost["truncate", "decoder"]) < t.ALPHA:
        raise ValueError("under truncation the decoder mask's cost is significant")
    if any(cost[k, c].mean() <= 0 for k, c in cost if (k, c) != ("truncate", "decoder")):
        raise ValueError("an imperfect mask does not cost CSFR hole PSNR against the oracle")
    imp = {(k, c): vs(k, c, "best_classical") for k in kinds for c in imperfect}
    for (k, c), (diff, p) in imp.items():
        if (p < t.ALPHA) != (k == "truncate") or (k == "truncate" and diff <= 0):
            raise ValueError(f"{k} {c}: CSFR's difference to the best classical method is significant other "
                             f"than under truncation, or not ahead there")
    lama = {(k, c): vs(k, c, "lama") for k in kinds for c in imperfect}
    for (k, c), (diff, p) in lama.items():
        if (k, c) == ("flip", "decoder"):
            if diff >= 0:
                raise ValueError("with the decoder mask after a flipped byte CSFR is not behind LaMa")
        elif diff <= 0 or (p < t.ALPHA) != (k != "flip"):
            raise ValueError(f"{k} {c}: CSFR is not ahead of LaMa, or its lead is significant after a flipped "
                             f"byte or not significant otherwise")

    if any(shares(k, "offset", "false_neg_frac").mean() <= 0 for k in kinds):
        raise ValueError("the offset mask marks no intact pixel missing under some corruption")
    nothing = int(sum(shares("flip", "decoder", "missing_frac") == 0))
    if nothing != int(by["flip", "decoder", "csfr"]["n_nothing_to_fill"]):
        raise ValueError("masks_quality.csv and summary.csv count different flipped-byte cases with nothing to fill")
    shown = [float(by[k, c, m]["psnr_hole_mean"]) for k in kinds for c in conds
             for m in ("csfr", by[k, c, "csfr"]["vs_best_classical"], t.EXTERNAL)]
    others = [diff for kc, (diff, _) in lama.items() if kc != ("flip", "decoder")]
    return dict(zip(JPEG_NAMES, (
        str(sum(v == "govdocs1" for v in files.values())), str(sum(v == "nick_mikus_dftt" for v in files.values())),
        str(repeats), str(n_cases), str(sum(len(v) for v in damaged.values())), str(int(cfg["max_side"])),
        f"{inspect.signature(oracle_mask).parameters['thresh'].default:g}", str(int(cfg["offset_margin_rows"])),
        f"{min(shown):.2f}", f"{max(shown):.2f}",
        *(f"{np.median(shares(k, 'oracle', 'missing_frac')):.0f}" for k in kinds),
        f"{ora['truncate'][0]:.2f}", f"{ora['overwrite'][0]:.2f}", f"{-ora['flip'][0]:.2f}", f"{ora['flip'][1]:.2g}",
        f"{min(ora_lama):.2f}", f"{max(ora_lama):.2f}",
        f"{tv[0].mean():.2f}", _at_most(100 * max(float(np.mean(x > 0)) for x in tv), 0),
        f"{shares('truncate', 'decoder', 'coverage_of_oracle_loss').mean():.1f}",
        f"{shares('truncate', 'decoder', 'false_neg_frac').mean():.2f}",
        t.signed(-cost["truncate", "decoder"].mean()),
        f"{shares('overwrite', 'decoder', 'false_pos_frac').mean():.2f}", f"{cost['overwrite', 'decoder'].mean():.2f}",
        str(nothing), str(len(damaged["flip"])), f"{shares('flip', 'decoder', 'coverage_of_oracle_loss').mean():.1f}",
        _at_least(min(shares(k, 'offset', 'coverage_of_oracle_loss').mean() for k in kinds), 1),
        f"{np.median(shares('flip', 'offset', 'missing_frac')):.0f}",
        *(f"{cost[k, 'offset'].mean():.2f}" for k in kinds),
        t.signed(min(diff for diff, _ in imp.values())), t.signed(max(diff for diff, _ in imp.values())),
        f"{min(others):.2f}", f"{max(others):.2f}", f"{-lama['flip', 'decoder'][0]:.2f}",
        by["flip", "decoder", "csfr"]["n_cases"])))


BENCH_NAMES = ("benchBatch", "benchRepeats", "benchRssInterval", "benchCsfrMsMin", "benchCsfrMsMax",
               "benchCsfrItersMin", "benchCsfrItersMax", "benchGulMsMin", "benchDiffusionMsMax",
               "benchRecMsMin", "benchRecMsMax", "benchMemMax")
DIFFUSION = ("inpaint_telea", "inpaint_ns")


def _sweep_environment() -> dict | None:
    """The environment environment_macros states (the sweeps agree on it, or it raises)."""
    for s in SWEEPS:
        p = ROOT / "results" / s / "run_metadata.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))["environment"]
    return None


def bench_macros(d: Path = ROOT / "results" / "bench_v2", sweep_env: dict | None = None) -> dict[str, str]:
    """The cost of the methods (Section VI-K; Table BENCH_V2), from the bench's
    runtime_memory.csv and environment.json, pending while the table is
    (render_tables_v2.bench_v2: the bench writes environment.json when done).

      Batch, Repeats, RssInterval   the protocol: patches per batch, timed repeats,
                           resident-memory sampling interval (s)
      CsfrMs, CsfrIters    CSFR's milliseconds per patch and median iterations over the cells
      GulMsMin             block-DCT thresholding's fewest milliseconds per patch
      DiffusionMsMax       the most milliseconds per patch of Telea and Navier--Stokes
      RecMs                one CSFR record row (one imputed pixel of one patch), ms, over the cells;
                           the reconstruction times are per patch of a batch, so the two are not a ratio
      MemMax               the largest rise in resident memory of any method in any cell (MB), in the
                           call after the timed repeats (src/cost.py: the warm-up is not counted)
    Times are means of the repeats (run_bench_v2: ms_per_patch from mean_s). Bounds the text
    states as "at least" or "at most" are rounded outward.

    The text states the following, and the macros are refused if any fails: the
    bench ran in the environment of the sweeps (Python, PyTorch, OpenCV, cores);
    in every cell CSFR is faster than block-DCT thresholding and slower than both
    diffusion methods, and its TV-only arm takes more iterations and more time."""
    t = _tables()
    if t.bench_v2(d) is None:
        return _pending(*BENCH_NAMES)
    meta = json.loads((d / "environment.json").read_text(encoding="utf-8"))
    env, proto = meta["environment"], meta["protocol"]
    sweep_env = _sweep_environment() if sweep_env is None else sweep_env
    keys = ("python", "torch", "opencv", "cpu_count_physical")
    if sweep_env is None or any(env[k] != sweep_env[k] for k in keys):
        raise ValueError(f"the bench ran in another environment than the sweeps: "
                         f"{ {k: env[k] for k in keys} } vs { {k: (sweep_env or {}).get(k) for k in keys} }")
    by = {(r["cell"], r["method"]): r for r in _rows(d / "runtime_memory.csv")}
    cells = list(dict.fromkeys(c for c, _ in by))

    def ms(c: str, k: str) -> float:
        return float(by[c, k]["ms_per_patch"])

    def iters(c: str, k: str) -> float:
        return float(by[c, k]["iterations_median"])

    for c in cells:
        if not ms(c, "csfr") < ms(c, "guleryuz"):
            raise ValueError(f"{c}: CSFR is not faster than block-DCT thresholding")
        if not all(ms(c, k) < ms(c, "csfr") for k in DIFFUSION):
            raise ValueError(f"{c}: CSFR is not slower than the diffusion methods")
        if not (iters(c, "csfr_tv_only") > iters(c, "csfr") and ms(c, "csfr_tv_only") > ms(c, "csfr")):
            raise ValueError(f"{c}: the TV-only arm does not take more iterations and more time than CSFR")
    csfr_ms = [ms(c, "csfr") for c in cells]
    csfr_it = [iters(c, "csfr") for c in cells]
    rec = [float(by[c, "csfr"]["record_ms_per_query"]) for c in cells]
    return dict(zip(BENCH_NAMES, (
        str(int(proto["batch"])), str(int(proto["repeats"])), f"{float(proto['rss_sampling_interval_s']):g}",
        f"{min(csfr_ms):.0f}", f"{max(csfr_ms):.0f}", f"{min(csfr_it):.0f}", f"{max(csfr_it):.0f}",
        _at_least(min(ms(c, 'guleryuz') for c in cells), 0),
        _at_most(max(ms(c, k) for c in cells for k in DIFFUSION), 1),
        f"{min(rec):.0f}", f"{max(rec):.0f}",
        _at_most(max(float(r['rss_peak_delta_mb']) for r in by.values()), 0))))


FULLRES_FAMILIES = (("CF1_L3", "CFone"), ("CF2_L3", "CFtwo"), ("CF3_L3", "CFthree"))
FULLRES_NAMES = ("fullresNImages", "fullresNKodak", "fullresNMikus", "fullresNGov", "fullresItersMax",
                 *(f"fullres{w}{f}" for _, w in FULLRES_FAMILIES
                   for f in ("Class", "ClassN", "Lama", "LamaN", "Sec")),
                 "fullresRecSecMin", "fullresRecSecMax", "fullresCsfrMemMax")
FULLRES_CORPORA = {"kodak": "fullresNKodak", "nick_mikus_dftt": "fullresNMikus", "govdocs1": "fullresNGov"}
FULLRES_CLASSICAL = ("bilinear", "inpaint_telea", "inpaint_ns", "biharmonic", "guleryuz", "fsr", "shiftmap")
FULLRES_KODAK_SIDES = (512, 768)          # "of 768 x 512 pixels" (either orientation)


def fullres_macros(d: Path = ROOT / "results" / "fullres") -> dict[str, str]:
    """The full-resolution colour images (Section VI-J; Table FULLRES), from the
    run's per_image.csv and cost.csv, pending while the table is
    (render_tables_v2.fullres: every image, corruption and method, LaMa scored).

      NImages, N<corpus>   images in all and per corpus
      ItersMax             the most iterations of any channel of any CSFR solve
      <F>Class, <F>ClassN  CSFR minus the strongest classical method of the corruption
                           (by mean hole PSNR): the mean over images of the paired
                           difference (CF1: how far behind, a magnitude), and the images
                           CSFR is ahead in
      <F>Lama, <F>LamaN    the same against LaMa (signed)
      <F>Sec               CSFR's median seconds per Kodak image (one wall-clock call each)
      RecSec               the median seconds of one record row per Kodak image, range over
                           the corruptions
      CsfrMemMax           CSFR's largest rise in resident memory over the images (MB)

    The text states the following, and the macros are refused if any fails: every
    CSFR solve met the certificate on every channel; the Kodak images, and the
    GovDocs1 crops, are 768 x 512;
    under scattered loss block-DCT thresholding is the strongest method and CSFR is
    behind it in every image, and CSFR is significantly ahead of LaMa; under burst
    and contiguous loss CSFR is ahead of every classical method in the mean, the
    strongest of them is FSR, CSFR's difference to it is significant (Wilcoxon,
    p < 0.05), and its difference to LaMa is not."""
    t = _tables()
    if t.fullres(d) is None:
        return _pending(*FULLRES_NAMES)
    per, cost = _rows(d / "per_image.csv"), _rows(d / "cost.csv")
    corpus = {r["image"]: r["corpus"] for r in per}
    if set(corpus.values()) != set(FULLRES_CORPORA):
        raise ValueError(f"the text describes Kodak, Mikus and GovDocs1 images: {sorted(set(corpus.values()))}")
    sides = {tuple(sorted((int(r["H"]), int(r["W"])))) for r in per if r["corpus"] in ("kodak", "govdocs1")}
    if sides != {FULLRES_KODAK_SIDES}:
        raise ValueError(f"the text gives the Kodak images, and the GovDocs1 crops, as 768 x 512: {sorted(sides)}")
    csfr_cost = [r for r in cost if r["method"] == "csfr"]
    if any(int(r["n_converged"]) != 3 for r in csfr_cost):
        raise ValueError("a CSFR solve did not meet the certificate on every channel")
    psnr = {(r["corruption"], r["method"], r["image"]): float(r["psnr_hole"]) for r in per}
    images = sorted(corpus)

    def diff(c: str, other: str) -> np.ndarray:
        return np.array([psnr[c, "csfr", i] - psnr[c, other, i] for i in images])

    vals = {"fullresNImages": str(len(images)), "fullresItersMax": str(max(int(r["iterations_max"]) for r in csfr_cost)),
            **{name: str(sum(v == k for v in corpus.values())) for k, name in FULLRES_CORPORA.items()}}
    for c, w in FULLRES_FAMILIES:
        mean = {k: np.mean([psnr[c, k, i] for i in images]) for k in FULLRES_CLASSICAL}
        best = max(mean, key=mean.get)
        dc, dl = diff(c, best), diff(c, t.EXTERNAL)
        if c == "CF1_L3":
            if best != "guleryuz" or (dc >= 0).any():
                raise ValueError(f"CF1: the text has CSFR behind block-DCT thresholding, the strongest classical "
                                 f"method, in every image: strongest {best}, ahead in {int((dc >= 0).sum())}")
            vals[f"fullres{w}Class"] = f"{-dc.mean():.2f}"
            if not (dl.mean() > 0 and _wilcoxon_p(dl) < 0.05):
                raise ValueError(f"CF1: the text has CSFR significantly ahead of LaMa under scattered loss: "
                                 f"mean {dl.mean():+.2f}, p {_wilcoxon_p(dl):.3g}")
        else:
            if not _wilcoxon_p(dl) >= 0.05:
                raise ValueError(f"{c}: the text has CSFR's difference to LaMa not significant under burst and "
                                 f"contiguous loss: p {_wilcoxon_p(dl):.3g}")
            if not all(np.mean(diff(c, k)) > 0 for k in FULLRES_CLASSICAL):
                raise ValueError(f"{c}: CSFR is not ahead of every classical method in the mean")
            if best != "fsr" or not _wilcoxon_p(dc) < 0.05:
                raise ValueError(f"{c}: the text has CSFR significantly ahead of FSR, the strongest classical "
                                 f"method: strongest {best}, p {_wilcoxon_p(dc):.3g}")
            vals[f"fullres{w}Class"] = f"{dc.mean():.2f}"
        vals[f"fullres{w}ClassN"] = str(int((dc > 0).sum()))
        vals[f"fullres{w}Lama"] = t.signed(dl.mean())
        vals[f"fullres{w}LamaN"] = str(int((dl > 0).sum()))
        kodak = [r for r in csfr_cost if r["corruption"] == c and r["corpus"] == "kodak"]
        vals[f"fullres{w}Sec"] = f"{np.median([float(r['seconds']) for r in kodak]):.0f}"
    rec = [np.median([float(r["record_seconds"]) for r in csfr_cost if r["corruption"] == c and r["corpus"] == "kodak"])
           for c, _ in FULLRES_FAMILIES]
    vals.update(fullresRecSecMin=f"{min(rec):.0f}", fullresRecSecMax=f"{max(rec):.0f}",
                fullresCsfrMemMax=_at_most(max(float(r["rss_peak_delta_mb"]) for r in csfr_cost), 0))
    return {k: vals[k] for k in FULLRES_NAMES}


OCR_NAMES = ("ocrNCrops", "ocrNDocs", "ocrPerDocMax", "ocrConfMin", "ocrHeightMin", "ocrHeightMax", "ocrNSeeds",
             "ocrEasyocr", "ocrNCells", "ocrClassDiffMin", "ocrClassDiffMax", "ocrClassSigN", "ocrLamaScatterMin",
             "ocrLamaScatterMax", "ocrLamaStructSigN", "ocrLamaStructN")
OCR_CROP = [64, 256]                 # "each scaled to 64 x 256 pixels"


def ocr_macros(d: Path = ROOT / "results" / "ocr", manifest: Path = ROOT / "data" / "ocr" / "manifest.json"
               ) -> dict[str, str]:
    """The OCR task (Section VI-L; Table OCR; scripts/run_ocr_task.py), from its
    crop manifest, per_crop.csv and summary.csv, pending while the table is
    (render_tables_v2.ocr: every cell and method, LaMa recognised).

      NCrops, NDocs, NSeeds        crops, the GovDocs1 files they come from, mask seeds
      PerDocMax, ConfMin,          the crop selection: at most so many lines a file,
      HeightMin, HeightMax           detection confidence, box height in pixels
      Easyocr, NCells              the recogniser's version; family-level cells
      ClassDiffMin/Max, ClassSigN  CSFR's CER minus the strongest classical method's
                                   (both seed-averaged per crop, mean over crops), range
                                   over cells, and the cells where the paired difference
                                   is significant (Wilcoxon by crop, p < ALPHA, uncorrected)
      LamaScatterMin/Max           LaMa's CER minus CSFR's under scattered loss (CF1)
      LamaStructSigN, LamaStructN  of the burst and overwrite cells (CF2, CF3), those where
                                   CSFR's CER is significantly above LaMa's, and their number

    The text states the following, and the macros are refused if any fails: every
    crop is 64 x 256 and every cell reads every crop under every seed; CSFR's CER is
    above the strongest classical method's in every cell; under scattered loss it is
    below LaMa's at every level, significantly; under burst damage and overwrite it is
    above LaMa's in every cell; under truncation (CF4) no difference to LaMa is
    significant."""
    t = _tables()
    if t.ocr(d) is None:
        return _pending(*OCR_NAMES)
    man = json.loads(manifest.read_text(encoding="utf-8"))
    sel = man["selection"]
    if sel["crop"] != OCR_CROP:
        raise ValueError(f"the text gives the crops as 64 x 256: {sel['crop']}")
    summary, per = _rows(d / "summary.csv"), _rows(d / "per_crop.csv")
    n_crops, seeds = len(man["crops"]), {r["seed"] for r in per}
    cells = sorted({(r["family"], r["level"]) for r in summary})
    have = {(r["family"], r["level"], r["seed"]) for r in per}
    if any(int(r["n_crops"]) != n_crops for r in summary) or any((*c, s) not in have for c in cells for s in seeds):
        raise ValueError(f"the text has every cell read every crop ({n_crops}) under every seed")
    cs = {(r["family"], r["level"]): r for r in summary if r["method"] == "csfr"}
    dc = {c: float(cs[c]["cer_diff_vs_best_classical"]) for c in cells}
    pc = {c: float(cs[c]["p_wilcoxon_vs_best_classical"]) for c in cells}
    dl = {c: float(cs[c]["cer_diff_vs_lama"]) for c in cells}
    pl = {c: float(cs[c]["p_wilcoxon_vs_lama"]) for c in cells}
    alpha = t.ALPHA
    if not all(v > 0 for v in dc.values()):
        raise ValueError(f"the text has CSFR's CER above the strongest classical method's in every cell: "
                         f"{[c for c in cells if dc[c] <= 0]}")
    scatter = [c for c in cells if c[0] == "CF1"]
    if not all(dl[c] < 0 and pl[c] < alpha for c in scatter):
        raise ValueError("the text has CSFR's CER significantly below LaMa's at every CF1 level: "
                         f"{[(c, dl[c], pl[c]) for c in scatter]}")
    struct = [c for c in cells if c[0] in ("CF2", "CF3")]
    if not all(dl[c] > 0 for c in struct):
        raise ValueError(f"the text has CSFR's CER above LaMa's in every CF2 and CF3 cell: "
                         f"{[c for c in struct if dl[c] <= 0]}")
    if any(pl[c] < alpha for c in cells if c[0] == "CF4"):
        raise ValueError("the text has no significant difference to LaMa under CF4 truncation")
    return {"ocrNCrops": str(n_crops), "ocrNDocs": str(len({c["file"] for c in man["crops"]})),
            "ocrPerDocMax": str(sel["per_document_max"]), "ocrConfMin": f"{sel['conf_min']:g}",
            "ocrHeightMin": str(sel["height_px"][0]), "ocrHeightMax": str(sel["height_px"][1]),
            "ocrNSeeds": str(len(seeds)), "ocrEasyocr": man["environment"]["easyocr"], "ocrNCells": str(len(cells)),
            "ocrClassDiffMin": f"{min(dc.values()):.3f}", "ocrClassDiffMax": f"{max(dc.values()):.3f}",
            "ocrClassSigN": str(sum(pc[c] < alpha for c in cells)),
            "ocrLamaScatterMin": f"{min(-dl[c] for c in scatter):.3f}",
            "ocrLamaScatterMax": f"{max(-dl[c] for c in scatter):.3f}",
            "ocrLamaStructSigN": str(sum(pl[c] < alpha for c in struct)), "ocrLamaStructN": str(len(struct))}


DS_CLASSIFIERS = (("cnn", "Cnn"), ("resnet", "Resnet"))
DS_NOT_CLASSICAL = ("zero_fill", "csfr", "csfr_tv_only", "lama")   # the floor, CSFR and its arm, the external model
DS_PER_CLASSIFIER = ("ClassDiffMin", "ClassDiffMax", "ClassBehindN", "ClassAheadN", "LamaBehindN", "LamaAheadN",
                     "EceCsfrMin", "EceCsfrMax", "EceAllMax", "AurcLowerN")
DS_NAMES = ("dsNTest", "dsNSeeds", "dsNCalib", "dsNCells", "dsEceBins", "dsResnetEpochs",
            *(f"ds{x}{w}" for x in ("Clean", "Temp") for _, w in DS_CLASSIFIERS),
            *(f"ds{w}{f}" for _, w in DS_CLASSIFIERS for f in DS_PER_CLASSIFIER))
DS_CONFIGS = (ROOT / "configs" / "downstream_v2_cnn.yaml", ROOT / "configs" / "downstream_v2_resnet.yaml")


def downstream_macros(d: Path = ROOT / "results" / "downstream_v2", configs: tuple[Path, Path] = DS_CONFIGS
                      ) -> dict[str, str]:
    """Digit classification on corrupted SVHN (Section VI-L; Table DOWNSTREAM_V2;
    scripts/run_downstream.py, run_downstream_stats_v2.py), from the two configs,
    each classifier's environment.json, stats/metrics.csv and stats/stats.csv and
    the saved ResNet, pending while the table is (render_tables_v2.downstream_v2:
    both classifiers, every cell and method, LaMa scored, the clean images).

      NTest, NSeeds, NCalib, NCells  evaluation images, mask seeds, calibration images, cells
      EceBins                        the bins of expected_calibration_error (its default)
      ResnetEpochs                   the epochs the saved ResNet was trained for
      Clean<W>, Temp<W>              accuracy on the clean evaluation images; the fitted temperature
    and per classifier W (Cnn, Resnet):
      ClassDiffMin/Max               per family, CSFR's accuracy minus that of the strongest classical
                                     method of the family (highest mean over its levels), both as means
                                     over the levels; range over the families, signed
      ClassBehindN, ClassAheadN      cells where CSFR is significantly behind / ahead of the strongest
                                     classical method of the cell (exact McNemar, Holm p < ALPHA)
      LamaBehindN, LamaAheadN        the same against LaMa
      EceCsfrMin/Max, EceAllMax      CSFR's ECE of the scaled confidence over the cells; the largest ECE
                                     of any method in any cell
      AurcLowerN                     cells where CSFR's area under the risk-coverage curve is below that
                                     of the strongest classical method of the cell

    The text states the following, and the macros are refused if any fails: both
    classifiers read the same images under the same protocol; every cell holds every
    image under every seed; each temperature is fitted on the stated number of clean
    images disjoint from the evaluation images; with each classifier, CSFR's accuracy
    is below that of the strongest classical method in every family and significantly
    above it in no cell; and CSFR's ECE is higher at the most severe level than at the
    mildest in every family."""
    import inspect

    import yaml
    from downstream import expected_calibration_error
    t = _tables()
    if t.downstream_v2(d / "stats") is None:
        return _pending(*DS_NAMES)
    cfgs = [yaml.safe_load(p.read_text(encoding="utf-8")) for p in configs]
    shared = ("seeds", "n_test", "calibration_n", "families", "levels", "methods")
    if any(cfgs[0][k] != cfgs[1][k] for k in shared):
        raise ValueError(f"the text gives one protocol for both classifiers: {[k for k in shared if cfgs[0][k] != cfgs[1][k]]}")
    cfg = cfgs[0]
    families, levels = cfg["families"], list(cfg["levels"])
    cells = [(f, lvl) for f in families for lvl in levels]
    met, st = _rows(d / "stats" / "metrics.csv"), _rows(d / "stats" / "stats.csv")
    n_cell = cfg["n_test"] * len(cfg["seeds"])
    if any(int(r["n"]) != n_cell for r in met if r["family"] != "clean"):
        raise ValueError(f"the text has every cell read every image under every seed ({n_cell})")
    epochs = _saved_classifier(d / "classifier_resnet.pt")["meta"]["epochs"]
    vals = {"dsNTest": str(cfg["n_test"]), "dsNSeeds": str(len(cfg["seeds"])), "dsNCalib": str(cfg["calibration_n"]),
            "dsNCells": str(len(cells)), "dsResnetEpochs": str(epochs),
            "dsEceBins": str(inspect.signature(expected_calibration_error).parameters["n_bins"].default)}
    classical = [k for k in cfg["methods"] if k not in DS_NOT_CLASSICAL]
    for c, w in DS_CLASSIFIERS:
        env = json.loads((d / c / "environment.json").read_text(encoding="utf-8"))
        cal = env["calibration"]
        if cal.get("disjoint_from_evaluation") is not True or cal.get("n") != cfg["calibration_n"]:
            raise ValueError(f"{c}: the text has the temperature fitted on {cfg['calibration_n']} clean images "
                             f"disjoint from the evaluation images: {cal}")
        rows = [r for r in met if r["classifier"] == c]
        cell = {(r["family"], r["level"], r["method"]): r for r in rows if r["family"] != "clean"}
        acc = {k: float(r["accuracy"]) for k, r in cell.items()}
        sig = {(r["family"], r["level"], r["method"]): (float(r["p_holm"]), int(r["statistic"]))
               for r in st if r["classifier"] == c}
        diffs = []
        for f in families:
            mean = {k: np.mean([acc[f, lvl, k] for lvl in levels]) for k in (*classical, "csfr")}
            diffs.append(mean["csfr"] - max(mean[k] for k in classical))
        best = {x: max(classical, key=lambda k: acc[(*x, k)]) for x in cells}

        def significant(other, sign: int) -> int:
            return sum(sig[x[0], x[1], other(x)][0] < t.ALPHA and sign * sig[x[0], x[1], other(x)][1] > 0
                       for x in cells)

        if max(diffs) >= 0 or significant(best.get, 1):
            raise ValueError(f"{c}: the text has CSFR's accuracy below the strongest classical method's in every "
                             f"family and significantly above it in no cell: family differences {diffs}, "
                             f"{significant(best.get, 1)} cells ahead")
        ece = {x: float(cell[(*x, "csfr")]["ece_ts"]) for x in cells}
        if any(ece[f, levels[-1]] <= ece[f, levels[0]] for f in families):
            raise ValueError(f"{c}: the text has CSFR's ECE higher at {levels[-1]} than at {levels[0]} in every family")
        ece_csfr = list(ece.values())
        vals.update({
            f"dsClean{w}": f"{float(next(r for r in rows if r['family'] == 'clean')['accuracy']):.3f}",
            f"dsTemp{w}": f"{env['temperature']:.2f}",
            f"ds{w}ClassDiffMin": t.signed(min(diffs), 3), f"ds{w}ClassDiffMax": t.signed(max(diffs), 3),
            f"ds{w}ClassBehindN": str(significant(best.get, -1)), f"ds{w}ClassAheadN": str(significant(best.get, 1)),
            f"ds{w}LamaBehindN": str(significant(lambda x: "lama", -1)),
            f"ds{w}LamaAheadN": str(significant(lambda x: "lama", 1)),
            f"ds{w}EceCsfrMin": f"{min(ece_csfr):.3f}", f"ds{w}EceCsfrMax": f"{max(ece_csfr):.3f}",
            f"ds{w}EceAllMax": f"{max(float(r['ece_ts']) for r in cell.values()):.3f}",
            f"ds{w}AurcLowerN": str(sum(float(cell[(*x, 'csfr')]['aurc_ts']) < float(cell[(*x, best[x])]['aurc_ts'])
                                       for x in cells))})
    return {k: vals[k] for k in DS_NAMES}


def _saved_classifier(path: Path) -> dict:
    """A saved classifier's payload (state_dict, meta, arch)."""
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


SOLVER_NAMES = ("solverNPatches", "solverRetimeSeed", "solverScatterDiffMax", "solverAdamLongGainMin",
                "solverAdamLongGainMax", "solverFistaOverLongMin", "solverFistaOverLongMax", "solverGainMin",
                "solverGainMax", "solverTolLoose", "solverTolTight", "solverTolDiffMax", "solverItersMin",
                "solverItersMax", "solverSecMin", "solverSecMax", "solverAdamSecMin", "solverAdamSecMax",
                "solverTraceLossMinIter", "solverTraceLossMinPsnr", "solverTraceLossRatio", "solverTraceLastIter",
                "solverTraceFinalPsnr", "solverSettleTol", "solverTraceSettledIter", "solverTraceGapFirst",
                "solverTraceGapLast")
SOLVER_SETTLE_DB = 0.01          # "stays within 0.01 dB of its final value"
STRUCTURED = ("CF2", "CF3", "CF4")


def solver_macros(d: Path = ROOT / "results" / "solver_comparison") -> dict[str, str]:
    """The solver comparison on the released DFRWS 2006 patches and masks
    (Section VI-B; scripts/run_solver_comparison.py), from the family means of
    quality_vs_compute.csv, per_cell.csv and the convergence trace:

      ScatterDiffMax     CF1: the largest difference in hole PSNR between the arms
                         scored at every seed
      AdamLongGain       CF2-CF4: Adam at four times the budget minus the released run
      FistaOverLong      CF2-CF4: the convergent solver at the default tolerance minus
                         Adam at four times the budget
      Gain               CF2-CF4: the convergent solver minus the released run
      TolDiffMax         the largest |hole PSNR| difference of any cell between the
                         loosest and the tightest tolerance
      Iters, Sec         at the default tolerance: the range over families of the median
                         iterations and of the mean seconds per cell; AdamSec for 2400
                         Adam iterations on the same CPU
      Trace*             the traced cell: the iteration of Adam's lowest own loss, its
                         hole PSNR there and its last loss over that minimum; the last
                         traced iteration and the convergent solver's hole PSNR there;
                         the first traced iteration from which that PSNR stays within
                         SOLVER_SETTLE_DB of its final value; its first and last gap

    The text states the following, and the macros are refused if any fails: the
    CPU re-run of the released budget reproduces the released outputs bit for bit;
    the convergent solver met the certificate on every patch at every tolerance;
    under CF2-CF4 the longer Adam run gains over the released one, the convergent
    solver is ahead of the longer run, and the longer run recovers more than half
    of the total gain in every family; on the traced cell Adam's hole PSNR rises at
    every point and its loss is still falling at the released budget."""
    summ_p, cells_p = d / "quality_vs_compute.csv", d / "per_cell.csv"
    traces = sorted(d.glob("trace_*.csv"))
    if not (summ_p.exists() and cells_p.exists() and traces):
        return _pending(*SOLVER_NAMES)
    summ = {(r["arm"], r["family"]): r for r in _rows(summ_p)}
    cells = _rows(cells_p)
    tols = sorted({float(r["arm"].split("gap")[1]) for r in cells if r["arm"].startswith("fista_gap")})
    default, loose, tight = (f"fista_gap{t:.0e}" for t in (SolverConfig().tol, tols[-1], tols[0]))
    if default not in {r["arm"] for r in cells}:
        raise ValueError(f"{cells_p.name}: no arm at the default tolerance ({default})")

    def psnr(arm: str, fam: str) -> float:
        return float(summ[arm, fam]["psnr_hole"])

    n_patches = {int(r["n"]) for r in cells}
    if len(n_patches) != 1:
        raise ValueError(f"{cells_p.name}: cells of different sizes {sorted(n_patches)}")
    rerun = [r for r in cells if r.get("max_abs_diff_vs_released", "") != ""]
    if not rerun or any(float(r["max_abs_diff_vs_released"]) != 0.0 for r in rerun):
        raise ValueError("the CPU re-run of the released budget does not reproduce the released outputs")
    if any(int(r["n_converged"]) != int(r["n"]) for r in cells if r["arm"].startswith("fista")):
        raise ValueError("a convergent-solver cell where a patch did not meet the certificate")
    long_gain = [psnr("adam2400_cpu", f) - psnr("adam600_released", f) for f in STRUCTURED]
    over_long = [psnr(default, f) - psnr("adam2400_cpu", f) for f in STRUCTURED]
    gain = [psnr(default, f) - psnr("adam600_released", f) for f in STRUCTURED]
    if min(long_gain) <= 0 or min(over_long) <= 0:
        raise ValueError("under CF2-CF4 the longer Adam run does not gain, or the convergent solver is not ahead")
    if any(lg <= g / 2 for lg, g in zip(long_gain, gain)):
        raise ValueError("a structured family where the longer Adam run recovers at most half of the gain")
    scatter = [psnr(a, "CF1") for a in ("adam600_released", "adam2400_cpu", default)]
    by_cell = {(r["arm"], r["cell"], r["seed"]): float(r["psnr_hole"]) for r in cells}
    tol_diff = max(abs(by_cell[loose, c, s] - by_cell[tight, c, s]) for (a, c, s) in by_cell if a == loose)
    fams = sorted({f for (_, f) in summ})

    trace = _rows(traces[0])
    adam = [r for r in trace if r["arm"] == "adam"]
    fista = [r for r in trace if r["arm"] == "fista"]
    if level_trend([float(r["psnr_hole"]) for r in adam]) != "rises":
        raise ValueError("Adam's traced hole PSNR does not rise at every point")
    loss = [float(r["objective"]) for r in adam]
    budget = int(float(summ["adam600_released", fams[0]]["iterations_median"]))
    at = [int(r["iter"]) for r in adam].index(budget)
    if not (at + 1 < len(loss) and loss[at + 1] < loss[at]):
        raise ValueError("Adam's traced loss is not still falling at the released budget")
    lowest = loss.index(min(loss))
    final = float(fista[-1]["psnr_hole"])
    settled = next(r["iter"] for i, r in enumerate(fista)
                   if all(abs(float(q["psnr_hole"]) - final) <= SOLVER_SETTLE_DB for q in fista[i:]))
    fmt = "{:.2f}".format
    return dict(zip(SOLVER_NAMES, (
        str(n_patches.pop()), ", ".join(sorted({r["seed"] for r in rerun})), fmt(max(scatter) - min(scatter)),
        fmt(min(long_gain)), fmt(max(long_gain)), fmt(min(over_long)), fmt(max(over_long)),
        fmt(min(gain)), fmt(max(gain)), _sci(tols[-1]), _sci(tols[0]), f"{tol_diff:.3f}",
        f"{min(float(summ[default, f]['iterations_median']) for f in fams):.0f}",
        f"{max(float(summ[default, f]['iterations_median']) for f in fams):.0f}",
        f"{min(float(summ[default, f]['seconds_per_cell']) for f in fams):.0f}",
        f"{max(float(summ[default, f]['seconds_per_cell']) for f in fams):.0f}",
        f"{min(float(summ['adam2400_cpu', f]['seconds_per_cell']) for f in fams):.0f}",
        f"{max(float(summ['adam2400_cpu', f]['seconds_per_cell']) for f in fams):.0f}",
        adam[lowest]["iter"], f"{float(adam[lowest]['psnr_hole']):.1f}", f"{loss[-1] / min(loss):.1f}",
        fista[-1]["iter"], f"{final:.1f}", f"{SOLVER_SETTLE_DB:g}", settled,
        f"{float(fista[0]['gap_max']):.1f}", _sci(float(fista[-1]["gap_max"]), 1))))


def all_comparison_macros(results: Path = ROOT / "results") -> dict[str, str]:
    return {k: v for prefix, s in COMPARISON_SWEEPS.items()
            for k, v in comparison_macros(prefix, results / s).items()}


def render() -> str:
    macros = {**config_macros(), **calibration_macros(), **corpus_macros(), **method_macros(),
              **environment_macros(), **stats_macros(), **fidelity_macros(), **fallback_macros(),
              **bu_macros(), **shiftmap_macros(), **dictlearn_cap_macros(), **coherence_macros(),
              **r1_hole_whole_macros(), **all_comparison_macros(), **mechanism_macros(),
              **ablation_macros(), **record_fidelity_macros(), **record_comparison_macros(),
              **oracle_macros(), **bu_result_macros(), **solver_macros(),
              **convergence_macros(), **maskerr_macros(), **jpeg_macros(), **bench_macros(),
              **fullres_macros(), **ocr_macros(), **downstream_macros()}
    lines = ["% GENERATED by scripts/render_numbers_v2.py. Do not edit; re-run the script.",
             "% Every number stated in the running text of the revised manuscript."]
    for k in sorted(macros):
        lines.append(f"\\providecommand{{\\{k}}}{{{macros[k]}}}")
    return "\n".join(lines) + "\n"


def main() -> int:
    text = render()
    OUT.write_text(text, encoding="utf-8")
    pending = text.count(PLACEHOLDER)
    print(f"[numbers] wrote {OUT}; {pending} macro(s) pending a result")
    return 0


if __name__ == "__main__":
    sys.exit(main())
