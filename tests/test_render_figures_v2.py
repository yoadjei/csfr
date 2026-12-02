"""Round-2 figures: the record walkthrough recomputes what it shows from a saved
reconstruction, refuses inputs that are not that reconstruction, and writes a
vector PDF with embedded fonts that is the same bytes on every run."""
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from csfr_solver import SolverConfig, solve  # noqa: E402
from masks import make_mask  # noqa: E402


def _mod():
    spec = importlib.util.spec_from_file_location("figures_v2", ROOT / "scripts" / "render_figures_v2.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_spread_keeps_order_and_gap_inside_the_span():
    m = _mod()
    assert m.spread([5, 6, 7], gap=3, lo=0, hi=20) == [5, 8, 11]
    assert m.spread([7, 5], gap=3, lo=0, hi=20) == [8, 5]          # input order kept
    assert m.spread([18, 19], gap=3, lo=0, hi=20) == [17, 20]       # pushed back inside
    assert m.spread([0], gap=3, lo=0, hi=20) == [0]


def test_sci():
    m = _mod()
    assert m.sci(1.678e-11) == r"$1.7\times10^{-11}$"
    assert m.sci(-1.4e-10) == r"$-1.4\times10^{-10}$"
    assert m.sci(0.0) == "0"


def _sweep(tmp_path, cell="CF3_L3", n=2, size=16):
    """A one-cell sweep directory as run_sweep_v2 leaves it, for n small patches."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:size, 0:size]
    patches = np.stack([np.clip(60 + 6 * xx + 3 * yy + rng.normal(0, 8, (size, size)), 0, 255)
                        for _ in range(n)]).astype(np.float32)
    M = make_mask(patches.shape, "CF3", 0.5, np.random.default_rng(0))
    y = patches * M
    cfg = SolverConfig(tol=1e-6, max_iter=20000, init="zero", dtype="float64")
    X, cert = solve(torch.from_numpy(y), torch.from_numpy(M), cfg)
    assert bool(cert.converged.all())
    d = tmp_path / "sweep" / cell / "seed0"
    d.mkdir(parents=True)
    np.save(d / "y.npy", y)
    np.save(d / "mask.npy", M)
    np.save(d / "x_hat_csfr.npy", X.numpy().astype(np.float32))
    (d / "metrics.json").write_text(json.dumps({"methods": {"csfr": {"solver": asdict(cfg)}}}))
    np.save(tmp_path / "patches.npy", patches)
    return {"sweep": tmp_path / "sweep", "patches_path": tmp_path / "patches.npy", "cell": cell,
            "seed": 0, "patch": 0}, M


def test_walkthrough_is_pending_without_its_cell(tmp_path):
    m = _mod()
    assert m.record_walkthrough(fig_dir=tmp_path / "fig", data_dir=tmp_path / "data",
                                sweep=tmp_path, patches_path=tmp_path / "none.npy") is None
    assert not (tmp_path / "fig").exists()


def test_walkthrough_records_the_queried_rows_and_a_validated_column(tmp_path):
    m = _mod()
    kw, M = _sweep(tmp_path)
    pdf = m.record_walkthrough(fig_dir=tmp_path / "fig", data_dir=tmp_path / "data", **kw)
    doc = pdf.read_bytes()
    assert b"/FontFile2" in doc and b"/Type3" not in doc            # embedded TrueType, no bitmap fonts
    numbers = json.loads((tmp_path / "data" / "record_walkthrough.json").read_text())
    observed = M[0] == 1
    assert [tuple(r["pixel"]) for r in numbers["rows"]] == m.imputed_queries(observed)
    assert tuple(numbers["column_pixel"]) == m.observed_queries(observed)[0][1]
    assert numbers["n_observed"] == int(observed.sum())
    for r in numbers["rows"]:
        assert abs(r["affine_defect"]) < 1e-8                       # exact rows sum to one
        assert r["cg_residual"] <= asdict(m.RecordConfig())["cg_rtol"]
    assert [c["delta"] for c in numbers["column"]] == list(m.WALK_DELTAS)
    assert all(c["ref_converged"] and c["rel_l2_error_ref"] < 0.1 for c in numbers["column"])

    again = m.record_walkthrough(fig_dir=tmp_path / "fig2", data_dir=tmp_path / "data2", **kw)
    assert again.read_bytes() == doc                                # no dates, same bytes


def test_walkthrough_refuses_an_output_it_cannot_reproduce(tmp_path):
    m = _mod()
    kw, _ = _sweep(tmp_path)
    x_path = kw["sweep"] / kw["cell"] / "seed0" / "x_hat_csfr.npy"
    x = np.load(x_path)
    x[0, -1, -1] += 1.0
    np.save(x_path, x)
    with pytest.raises(RuntimeError, match="differs from the sweep"):
        m.walkthrough_data(**kw)


def test_walkthrough_refuses_patches_that_are_not_the_observed_ones(tmp_path):
    m = _mod()
    kw, _ = _sweep(tmp_path)
    p = np.load(kw["patches_path"])
    np.save(kw["patches_path"], p[::-1].copy())
    with pytest.raises(RuntimeError, match="not the observed patch"):
        m.walkthrough_data(**kw)


def _records(tmp_path):
    """A sweep cell and the records_compare.csv that run_sensitivity_fidelity
    --records-compare writes for it."""
    import argparse
    m = _mod()
    kw, M = _sweep(tmp_path)
    args = argparse.Namespace(sweep_dir=str(kw["sweep"]), seed=0, patches=2)
    saved = tmp_path / "records_compare.csv"
    m._fid._write_csv(saved, m._fid.records_unit(args, kw["cell"]))
    return {"sweep": kw["sweep"], "saved": saved, "cell": kw["cell"], "seed": 0, "patch": 0,
            "n_patches": 2}, M


def test_record_comparison_is_pending_without_the_saved_records(tmp_path):
    m = _mod()
    kw, _ = _sweep(tmp_path)
    assert m.record_comparison(fig_dir=tmp_path / "fig", data_dir=tmp_path / "data", sweep=kw["sweep"],
                               saved=tmp_path / "none.csv", cell=kw["cell"]) is None
    assert not (tmp_path / "fig").exists()


def test_record_comparison_shows_the_saved_records_of_one_observed_pixel(tmp_path):
    m = _mod()
    kw, M = _records(tmp_path)
    pdf = m.record_comparison(fig_dir=tmp_path / "fig", data_dir=tmp_path / "data", **kw)
    doc = pdf.read_bytes()
    assert b"/FontFile2" in doc and b"/Type3" not in doc
    numbers = json.loads((tmp_path / "data" / "record_comparison.json").read_text())
    dist, k = m.observed_queries(M[0] == 1)[0]
    assert (numbers["query_distance"], tuple(numbers["query_pixel"])) == (1, k)
    assert [(r["method"], r["record"]) for r in numbers["records"]] == [(a, b) for a, b, _ in m.CMP_RECORDS]
    csfr = numbers["records"][0]
    assert csfr["support"] == numbers["n_hole"]                     # CSFR's column covers the hole
    again = m.record_comparison(fig_dir=tmp_path / "fig2", data_dir=tmp_path / "data2", **kw)
    assert again.read_bytes() == doc


def test_record_comparison_refuses_a_saved_row_it_does_not_reproduce(tmp_path):
    import csv
    m = _mod()
    kw, _ = _records(tmp_path)
    with kw["saved"].open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["patch"] == "0" and r["method"] == "bilinear" and r["record"] == "exact_barycentric"                 and r["query_distance"] == "1":
            r["l1_norm"] = str(float(r["l1_norm"]) + 0.5)
    m._fid._write_csv(kw["saved"], rows)
    with pytest.raises(RuntimeError, match="differs from the saved"):
        m.comparison_data(**kw)


def test_record_comparison_caption_holds_for_the_committed_numbers():
    """The caption of Fig. fig:records describes the committed figure's numbers."""
    tex = (ROOT / "paper" / "paper2_reconstruction.tex").read_text(encoding="utf-8")
    n = json.loads((ROOT / "results" / "figures_v2" / "record_comparison.json").read_text(encoding="utf-8"))
    rec = {(r["method"], r["record"]): r for r in n["records"]}
    csfr = rec["csfr", "implicit_function"]
    others = [r for key, r in rec.items() if key[0] != "csfr"]
    fd = lambda m, d: rec[m, f"finite_difference_delta{d}"]["l1_norm"]          # noqa: E731
    claims = {
        "the first patch of GovDocs1 under CF2~L3 at mask seed~0 and its first observed pixel at distance 1":
            (n["sweep"], n["cell"], n["seed"], n["patch"], n["query_distance"])
            == ("sweep_v2_govdocs1", "CF2_L3", 0, 0, 1),
        "The CSFR column is non-zero on every hole pixel, also in the part of the hole that does not touch $k$":
            csfr["support"] == n["n_hole"] and csfr["components_reached"] == n["n_hole_components"] > 1,
        "the other records are zero outside the part next to $k$":
            all(r["components_reached"] <= 1 for r in others),
        r"and the finite-difference records change with $\delta$":
            all(fd(m, 1) != fd(m, 4) for m in ("inpaint_telea", "inpaint_ns")),
        "linear below $10^{-3}$ of it": _mod().CMP_LINTHRESH == 1e-3,
    }
    for sentence, holds in claims.items():
        assert sentence in tex, f"caption sentence gone (update this test): {sentence}"
        assert holds, f"the caption says '{sentence}', which the committed numbers contradict"


def test_overview_is_pending_without_its_cell(tmp_path):
    m = _mod()
    assert m.method_overview(fig_dir=tmp_path / "fig", data_dir=tmp_path / "data", sweep=tmp_path) is None
    assert not (tmp_path / "fig").exists()


def test_overview_shows_the_row_of_the_first_queried_pixel(tmp_path):
    m = _mod()
    kw, M = _sweep(tmp_path)
    kw = {k: kw[k] for k in ("sweep", "cell", "seed", "patch")}
    pdf = m.method_overview(fig_dir=tmp_path / "fig", data_dir=tmp_path / "data", **kw)
    doc = pdf.read_bytes()
    assert b"/FontFile2" in doc and b"/Type3" not in doc
    numbers = json.loads((tmp_path / "data" / "method_overview.json").read_text())
    assert tuple(numbers["row_pixel"]) == m.imputed_queries(M[0] == 1)[0]
    assert numbers["gap"] <= m.SolverConfig(tol=1e-6).tol
    again = m.method_overview(fig_dir=tmp_path / "fig2", data_dir=tmp_path / "data2", **kw)
    assert again.read_bytes() == doc


def test_overview_caption_names_the_walkthrough_patch_and_pixel():
    tex = (ROOT / "paper" / "paper2_reconstruction.tex").read_text(encoding="utf-8")
    assert r"The patch and the pixel are those of Fig.~\ref{fig:record}(e)." in tex
    data = ROOT / "results" / "figures_v2"
    over = json.loads((data / "method_overview.json").read_text(encoding="utf-8"))
    walk = json.loads((data / "record_walkthrough.json").read_text(encoding="utf-8"))
    assert all(over[k] == walk[k] for k in ("sweep", "cell", "seed", "patch"))
    assert over["row_pixel"] == walk["rows"][0]["pixel"]                 # panel (e) is the first row


def test_reach_sums_the_column_at_each_distance():
    m = _mod()
    hole = np.zeros((5, 5), bool)
    hole[1:, 1:] = True
    col = np.zeros((5, 5))
    col[1, 1], col[2, 1], col[4, 4] = 0.5, -0.25, 2.0
    ds, mass = m.reach(col, (0, 0), hole)
    assert ds.tolist() == [1, 2, 3, 4] and mass.tolist() == [0.5, 0.25, 0.0, 2.0]


def test_every_included_figure_is_generated_and_current(tmp_path):
    r"""Each \includegraphics of the manuscript and the supplement names a PDF
    that a generator of render_figures_v2 writes, and the committed file is the
    generator's current output (checked where the inputs are present)."""
    import re
    m = _mod()
    paper = ROOT / "paper"
    included = sorted({g for p in ("paper2_reconstruction.tex", "paper2_supplementary.tex")
                       for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}",
                                           (paper / p).read_text(encoding="utf-8"))})
    assert included, "no figures included"
    for g in included:
        name = Path(g).stem
        assert g == f"figures/{name}.pdf" and name in m.FIGURES, f"{g} has no generator in render_figures_v2"
        fresh = m.FIGURES[name](fig_dir=tmp_path, data_dir=tmp_path / "data")
        if fresh is None:
            continue                                                 # inputs absent on this machine
        assert fresh.read_bytes() == (paper / g).read_bytes(), f"{g} is stale: run scripts/render_figures_v2.py"


def _paired(results, sweep, capfree=True):
    """A paired_tests.csv in which guleryuz is the strongest classical method of
    every cell, with LaMa scored."""
    import csv
    rows = []
    for fam in ("CF1", "CF2", "CF3", "CF4"):
        for lv in ("L1", "L2", "L3", "L4", "L5"):
            for method, d in (("guleryuz", -2.0), ("bilinear", 1.0), ("lama", 0.5)):
                rows.append({"sweep": sweep, "family": fam, "level": lv, "metric": "psnr_hole", "method": method,
                             "diff_mean": d, "ci_cluster_lo": d - 0.3, "ci_cluster_hi": d + 0.3,
                             "frac_images_csfr_leads": 0.4, "n_images": 10,
                             "diff_mean_capfree": (d + 1.0) if capfree else "",
                             "ci_cluster_lo_capfree": (d + 0.8) if capfree else "",
                             "ci_cluster_hi_capfree": (d + 1.2) if capfree else ""})
    out = results / sweep / "stats" / "paired_tests.csv"
    out.parent.mkdir(parents=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_accuracy_figure_is_pending_until_every_corpus_has_its_statistics(tmp_path):
    m = _mod()
    sweeps = [s for s, _ in m._tables.CAP_MECHANISM_CORPORA]
    for s in sweeps[:-1]:
        _paired(tmp_path, s)
    assert m.accuracy_by_level(fig_dir=tmp_path / "fig", data_dir=tmp_path / "data", results=tmp_path) is None
    assert not (tmp_path / "fig").exists()


def test_accuracy_figure_compares_with_the_strongest_method_and_lama(tmp_path):
    m = _mod()
    sweeps = [s for s, _ in m._tables.CAP_MECHANISM_CORPORA]
    for s in sweeps:
        _paired(tmp_path, s, capfree=(s != sweeps[-1]))
    pdf = m.accuracy_by_level(fig_dir=tmp_path / "fig", data_dir=tmp_path / "data", results=tmp_path)
    assert b"/FontFile2" in pdf.read_bytes() and b"/Type3" not in pdf.read_bytes()
    data = json.loads((tmp_path / "data" / "accuracy_by_level.json").read_text())
    names = [n for _, n in m._tables.CAP_MECHANISM_CORPORA]
    assert list(data["corpora"]) == names
    cell = data["corpora"][names[0]]["CF3_L2"]
    assert cell["method"] == "guleryuz"                                  # the most negative classical difference
    assert cell["best"] == {"diff": -2.0, "lo": -2.3, "hi": -1.7}
    assert cell["capfree"] == {"diff": -1.0, "lo": -1.2, "hi": -0.8}
    assert cell["lama"] == {"diff": 0.5, "lo": 0.2, "hi": 0.8}
    assert data["corpora"][names[-1]]["CF1_L1"]["capfree"] is None      # no cap-free value: not drawn


def test_pow10():
    m = _mod()
    assert m.pow10(1e-6) == "$10^{-6}$"
    assert m.pow10(2e-12) == m.sci(2e-12)


def _trace(d, budgets=(600,)):
    import csv
    d.mkdir(parents=True, exist_ok=True)
    with (d / "quality_vs_compute.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["family", "arm", "iterations_median"])
        w.writeheader()
        w.writerows({"family": fam, "arm": "adam600_released", "iterations_median": b}
                    for fam, b in zip(("CF1", "CF2", "CF3", "CF4"), budgets * 4))
    with (d / "trace_CF2_L5.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "iter", "psnr_hole", "objective", "objective_kind", "gap_max"])
        w.writeheader()
        for k, (pa, la, pf, g) in zip((25, 100, 600, 2400), ((8, 9.0, 8, 9.1), (9, 1.8, 10, 3.3),
                                                           (14, 1.3, 20.3, 0.19), (20, 2.8, 20.34, 1e-6))):
            w.writerow({"arm": "adam", "iter": k, "psnr_hole": pa, "objective": la, "objective_kind": "released",
                        "gap_max": ""})
            w.writerow({"arm": "fista", "iter": k, "psnr_hole": pf, "objective": 1.0, "objective_kind": "J",
                        "gap_max": g})
    return d


def test_convergence_figure_is_pending_without_the_trace(tmp_path):
    m = _mod()
    assert m.solver_convergence(fig_dir=tmp_path / "fig", data_dir=tmp_path / "data", d=tmp_path) is None
    assert not (tmp_path / "fig").exists()


def test_convergence_figure_draws_both_solvers_and_their_own_measures(tmp_path):
    m = _mod()
    pdf = m.solver_convergence(fig_dir=tmp_path / "fig", data_dir=tmp_path / "data", d=_trace(tmp_path / "sc"))
    assert b"/FontFile2" in pdf.read_bytes() and b"/Type3" not in pdf.read_bytes()
    data = json.loads((tmp_path / "data" / "solver_convergence.json").read_text())
    assert (data["cell"], data["seed"], data["budget"], data["tol"]) == ("CF2_L5", 0, 600, SolverConfig().tol)
    assert [r["iter"] for r in data["adam"]] == [r["iter"] for r in data["fista"]] == [25, 100, 600, 2400]
    assert data["adam"][2] == {"iter": 600, "psnr_hole": 14.0, "loss": 1.3}
    assert data["fista"][3] == {"iter": 2400, "psnr_hole": 20.34, "gap": 1e-6}


def test_convergence_figure_refuses_an_ambiguous_released_budget(tmp_path):
    with pytest.raises(ValueError):
        _mod().convergence_data(d=_trace(tmp_path, budgets=(600, 2400)))


COV_STRONG = {("cnn", "L1"): "guleryuz", ("cnn", "L3"): "biharmonic", ("cnn", "L5"): "fsr",
              ("resnet", "L1"): "bilinear", ("resnet", "L3"): "bilinear", ("resnet", "L5"): "telea"}


def _coverage(d, drop=None):
    """A coverage.csv written by run_downstream_stats_v2.coverage_rows itself, from
    100 synthetic images per curve: in each panel the classical method of
    COV_STRONG is right far more often than the others. `drop` leaves out the
    curve (classifier, level or "", method)."""
    import csv
    import yaml
    spec = importlib.util.spec_from_file_location("_dstats", ROOT / "scripts" / "run_downstream_stats_v2.py")
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    rng = np.random.default_rng(0)

    def images(acc):
        conf, right = rng.uniform(0.3, 1.0, 100), rng.uniform(0, 1, 100) < acc
        return [{"confidence": f"{x:.4f}", "confidence_ts": f"{x:.4f}", "correct": str(int(k))}
                for x, k in zip(conf, right)]

    methods = yaml.safe_load((ROOT / "configs" / "downstream_v2_cnn.yaml").read_text(encoding="utf-8"))["methods"]
    rows = []
    for c in ("cnn", "resnet"):
        rows += st.coverage_rows({"classifier": c, "family": "clean", "level": "", "method": "clean"}, images(0.95))
        for lvl in ("L1", "L2", "L3", "L4", "L5"):
            for m in methods:
                acc = 0.9 if m == COV_STRONG.get((c, lvl)) else 0.7 if m == "csfr" else 0.5
                rows += st.coverage_rows({"classifier": c, "family": "all", "level": lvl, "method": m}, images(acc))
    rows = [r for r in rows if (r["classifier"], r["level"], r["method"]) != drop]
    d.mkdir(parents=True, exist_ok=True)
    with (d / "coverage.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return d


def test_accuracy_coverage_waits_for_the_statistics(tmp_path):
    assert _mod().accuracy_coverage(fig_dir=tmp_path / "fig", data_dir=tmp_path / "data", d=tmp_path) is None
    assert not (tmp_path / "fig").exists()


@pytest.mark.parametrize("drop", [("resnet", "L3", "lama"), ("cnn", "", "clean")])
def test_accuracy_coverage_refuses_a_missing_curve(tmp_path, drop):
    with pytest.raises(ValueError, match="lacks"):
        _mod().accuracy_coverage_data(d=_coverage(tmp_path, drop=drop))


def test_accuracy_coverage_names_the_strongest_classical_method_of_each_panel(tmp_path):
    m = _mod()
    pdf = m.accuracy_coverage(fig_dir=tmp_path / "fig", data_dir=tmp_path / "data", d=_coverage(tmp_path / "stats"))
    assert b"/FontFile2" in pdf.read_bytes() and b"/Type3" not in pdf.read_bytes()
    numbers = json.loads((tmp_path / "data" / "accuracy_coverage.json").read_text())
    assert {(c, lvl): numbers[c][lvl]["strongest_classical"] for c in ("cnn", "resnet")
            for lvl in ("L1", "L3", "L5")} == COV_STRONG
    for c in ("cnn", "resnet"):                     # the clean curve is read where the statistics write it
        assert abs(numbers[c]["clean"] - 0.95) < 0.07
        assert numbers[c]["L3"]["classical"] > numbers[c]["L3"]["csfr"] > numbers[c]["L3"]["lama"]
    assert m._method_name("telea") == "Telea" and m._method_name("ns") == "Navier–Stokes"


def _jpeg_results(tmp_path, lama=True, scored=True, kinds=("truncate", "overwrite", "flip")):
    """A results directory as run_jpeg_corruption.py leaves it for the example
    file of the manifest, built with the driver's own build_case and seed."""
    import io

    import yaml
    from PIL import Image
    m = _mod()
    drv, fi = m._jpeg_driver(), m.JPEG_EX_FILE
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:96, 0:96]
    g = (128 + 60 * np.sin(xx / 7.0) + 40 * np.cos(yy / 5.0) + rng.normal(0, 8, (96, 96))).clip(0, 255)
    buf = io.BytesIO()
    Image.fromarray(g.astype(np.uint8)).save(buf, "JPEG", quality=85)
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.jpg").write_bytes(buf.getvalue())
    files = [{"file": f"other{i}.jpg", "corpus": "t", "mode": "L"} for i in range(fi)]
    files.append({"file": "a.jpg", "corpus": "t", "mode": "L"})
    (tmp_path / "manifest.json").write_text(json.dumps({"files": files}))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"manifest": str(tmp_path / "manifest.json"), "src_dir": str(src), "seed": 0,
                                   "max_side": 64, "offset_margin_rows": 2}))
    out = tmp_path / "out"
    for kind in kinds:
        c = drv.build_case(buf.getvalue(), kind, np.random.default_rng([0, fi, drv.KIND_INDEX[kind], 0]), 64, 2)
        cdir = out / "cases" / f"a_{kind}_r0"
        cdir.mkdir(parents=True)
        np.save(cdir / "clean.npy", c["clean"].astype(np.uint8))
        (cdir / "case.json").write_text(json.dumps(c["meta"]))
        for cond, M in c["masks"].items():
            d = cdir / cond
            d.mkdir()
            np.save(d / "y.npy", (c["decoded"] * M)[None].astype(np.float32))
            np.save(d / "mask.npy", M[None].astype(np.float32))
            np.save(d / "x_hat_csfr.npy", c["clean"][None].astype(np.float32))
            methods = {"csfr": {"kind": "csfr", "status": "done", "psnr_hole": 20.5}}
            if lama:
                np.save(d / "x_hat_lama.npy", c["clean"][None].astype(np.float32))
                methods["lama"] = ({"kind": "external", "status": "done", "psnr_hole": 21.25} if scored
                                   else {"kind": "external", "status": "pending"})
            (d / "metrics.json").write_text(json.dumps({"nothing_to_fill": False, "methods": methods}))
    return out, cfg


@pytest.mark.parametrize("lama,scored", [(False, False), (True, False)])
def test_jpeg_examples_are_pending_until_lama_is_scored(tmp_path, lama, scored):
    out, cfg = _jpeg_results(tmp_path, lama=lama, scored=scored)
    m = _mod()
    assert m.jpeg_examples(fig_dir=tmp_path / "fig", data_dir=tmp_path / "data", d=out, config=cfg) is None
    assert not (tmp_path / "fig").exists()


def test_jpeg_examples_are_pending_until_every_kind_has_run(tmp_path):
    out, cfg = _jpeg_results(tmp_path, kinds=("truncate", "overwrite"))
    assert _mod().jpeg_examples_data(d=out, config=cfg) is None


def test_jpeg_examples_show_the_saved_inputs_and_outputs(tmp_path):
    import pymupdf
    out, cfg = _jpeg_results(tmp_path)
    m = _mod()
    pdf = m.jpeg_examples(fig_dir=tmp_path / "fig", data_dir=tmp_path / "data", d=out, config=cfg)
    page = pymupdf.open(pdf)[0]
    assert abs(page.rect.width - 72 * m.TEXT_WIDTH_IN) < 0.5
    assert b"/FontFile2" in pdf.read_bytes() and b"/Type3" not in pdf.read_bytes()
    nums = json.loads((tmp_path / "data" / "jpeg_examples.json").read_text())
    assert (nums["file"], nums["repeat"], nums["mask"]) == ("a.jpg", 0, m.JPEG_EX_MASK)
    assert [r["kind"] for r in nums["rows"]] == ["truncate", "overwrite", "flip"]
    for r in nums["rows"]:
        assert r["case"] == f"a_{r['kind']}_r0" and r["psnr_hole"] == {"csfr": 20.5, "lama": 21.25}
        M = np.load(out / "cases" / r["case"] / "decoder" / "mask.npy")[0]
        assert r["masks"]["decoder"]["missing_frac"] == pytest.approx(float((M == 0).mean()))
        assert r["masks"]["oracle"]["false_pos_frac"] == 0.0


def test_jpeg_examples_refuse_an_input_they_do_not_reproduce(tmp_path):
    out, cfg = _jpeg_results(tmp_path)
    y = out / "cases" / "a_overwrite_r0" / "decoder" / "y.npy"
    np.save(y, np.load(y) + 1)
    with pytest.raises(ValueError, match="a_overwrite_r0/decoder"):
        _mod().jpeg_examples_data(d=out, config=cfg)


def test_jpeg_examples_refuse_a_case_without_visible_damage(tmp_path):
    import shutil
    out, cfg = _jpeg_results(tmp_path)
    for cond in ("oracle", "decoder", "offset"):
        shutil.rmtree(out / "cases" / "a_flip_r0" / cond)
    with pytest.raises(ValueError, match="no visible damage"):
        _mod().jpeg_examples_data(d=out, config=cfg)
