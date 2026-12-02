"""Generate the round-2 figures of the manuscript as vector PDFs.

    python scripts/render_figures_v2.py

Each figure is a pair of functions: a data function that reads saved results
(and recomputes what a figure needs from them) and returns None while those
results do not exist, and a draw function that writes paper/figures/<name>.pdf.
The numbers a figure shows are written next to it in
results/figures_v2/<name>.json. Text stays vector with embedded TrueType fonts;
image panels are embedded at their native resolution, one cell per pixel. The
PDFs carry no creation date, so an unchanged figure is byte-identical.

Figures so far:
  record_walkthrough  the sensitivity record of one CSFR reconstruction: three
                      imputed pixels' rows, how their weight falls off with
                      distance, and the perturb-and-re-solve check of one column.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, SymLogNorm  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, ScalarFormatter  # noqa: E402
from scipy.ndimage import label  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from csfr_objective import HI  # noqa: E402
from csfr_solver import SolverConfig, solve  # noqa: E402
from jpeg_corruption import mask_errors  # noqa: E402
from sensitivity import (RecordConfig, fidelity_patch, free_set,  # noqa: E402
                         sensitivity_column, sensitivity_row)

_spec = importlib.util.spec_from_file_location("_fid", ROOT / "scripts" / "run_sensitivity_fidelity.py")
_fid = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fid)
imputed_queries, observed_queries = _fid.imputed_queries, _fid.observed_queries

FIG_DIR = ROOT / "paper" / "figures"
DATA_DIR = ROOT / "results" / "figures_v2"

# the widths of ieeeaccess.cls (\textwidth 177.53 mm, \columnwidth 85.29 mm): a
# figure drawn at the width it is placed at prints its text at the sizes below
TEXT_WIDTH_IN = 177.53 / 25.4
COLUMN_WIDTH_IN = 85.29 / 25.4
# image panels are resampled (nearest) at this resolution when saved; at the
# default 100 dpi a 64-pixel patch drawn over 1.2 in became ~120 px, i.e. pixels
# of one or two device pixels
IMAGE_DPI = 600
STYLE = {"pdf.fonttype": 42, "ps.fonttype": 42,          # TrueType, embedded
         "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
         "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
         "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
         "xtick.color": "#52514e", "ytick.color": "#52514e", "text.color": "#0b0b0b"}
# categorical slots 1-3 of the dataviz reference palette (blue, orange, aqua):
# every pair passes the colour-vision checks on a light surface; aqua is below
# 3:1 contrast, so each series also has its own marker and a legend entry
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
MARKERS = ("o", "s", "^")
INK_MUTED = "#52514e"
# diverging: blue (negative) and red (positive) arms, neutral grey at zero
SIGNED = LinearSegmentedColormap.from_list(
    "signed", ["#184f95", "#5598e7", "#f0efec", "#e36f6e", "#a8302f"])
HOLE = "#f0efec"                     # the neutral grey: hole pixels in image panels


def _save(fig, name: str, fig_dir: Path) -> Path:
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"{name}.pdf"
    fig.savefig(path, format="pdf", dpi=IMAGE_DPI, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return path


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def sci(x: float, digits: int = 1) -> str:
    """1.7e-11 -> 1.7 x 10^-11 in mathtext; 0 -> 0."""
    if x == 0:
        return "0"
    m, e = f"{x:.{digits}e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


# ------------------------------------------------------------ record walkthrough

WALK_CELL, WALK_SEED, WALK_PATCH = "CF3_L5", 0, 0     # the patch whose manifest E6 writes
WALK_DELTAS = (0.25, 1.0, 4.0)
SAVED_CELL = ("y.npy", "mask.npy", "x_hat_csfr.npy", "metrics.json")    # what a sweep cell leaves


def resolve_saved(d: Path, patch: int):
    """Re-solve one patch of a saved sweep cell with the configuration the sweep
    recorded, and refuse it unless it converges to the saved output.
    Returns (y, M, X, certificate, config), each batch of one patch."""
    y = np.load(d / "y.npy")[patch:patch + 1]
    M = np.load(d / "mask.npy")[patch:patch + 1]
    cfg = SolverConfig(**json.loads((d / "metrics.json").read_text(encoding="utf-8"))["methods"]["csfr"]["solver"])
    X, cert = solve(torch.from_numpy(y), torch.from_numpy(M), cfg)
    dev = float(np.abs(X[0].numpy() - np.load(d / "x_hat_csfr.npy")[patch]).max())
    if not bool(cert.converged[0]) or dev > 1e-3:
        raise RuntimeError(f"{d}: re-solved patch {patch} differs from the sweep by {dev}")
    return y, M, X, cert, cfg


def walkthrough_data(sweep: Path = ROOT / "results" / "sweep_v2_govdocs1",
                     patches_path: Path = ROOT / "data" / "patches_govdocs1_v2.npy",
                     cell: str = WALK_CELL, seed: int = WALK_SEED, patch: int = WALK_PATCH,
                     deltas: tuple[float, ...] = WALK_DELTAS) -> dict | None:
    """Recompute the sensitivity record of one saved CSFR reconstruction.

    The patch is re-solved with the configuration the sweep recorded and checked
    against the saved output. Rows: the imputed pixels the fidelity experiment
    queries in its manifest (distance 1 and 3 from the observed region, and the
    deepest). Column: the observed pixel at distance 1 from the hole, predicted
    and measured by perturb-and-re-solve against the float64 reference solve, at
    each delta; the relative errors are checked against
    sensitivity.fidelity_patch, so the figure shows what the experiment measures.
    """
    d = sweep / cell / f"seed{seed}"
    if not all((d / f).exists() for f in SAVED_CELL):
        return None
    y, M, X, cert, cfg = resolve_saved(d, patch)
    truth = np.load(patches_path)[patch].astype(np.float32)
    if not np.array_equal(truth * M[0], y[0]):
        raise RuntimeError(f"{d}: patch {patch} of {patches_path.name} is not the observed patch")

    Mb = torch.from_numpy(M[0] == 1)
    yi = torch.from_numpy(y[0]).to(torch.float64)
    x = X[0].to(torch.float64)
    rc = RecordConfig()
    hole_dist = _fid.distance_transform_cdt(M[0] == 1, metric="chessboard")  # observed: distance to the hole
    rows = []
    for q in imputed_queries(M[0] == 1):
        w, info = sensitivity_row(x, yi, Mb, q, cfg, rc)
        rows.append({"pixel": list(q), "row": w.numpy(), "cg_iters": int(info["cg_iters"]),
                     "cg_residual": float(info["cg_residual"]), "support": int(info["support"]),
                     "affine_defect": info["affine_defect"]})

    dist, k = observed_queries(M[0] == 1)[0]
    free = free_set(x, Mb, rc.bound_margin)
    pred, _ = sensitivity_column(x, yi, Mb, k, cfg, rc)
    signs = [-1.0 if float(yi[k]) + dl > HI else 1.0 for dl in deltas]
    Y = yi.unsqueeze(0).repeat(len(deltas) + 1, 1, 1).clone()
    for j, (dl, s) in enumerate(zip(deltas, signs), start=1):
        Y[j][k] += s * dl
    Ms = Mb.to(torch.float64).unsqueeze(0).repeat(len(deltas) + 1, 1, 1)
    Xr, cr = solve(Y, Ms, replace(cfg, dtype="float64", tol=rc.ref_tol, max_iter=rc.ref_max_iter))
    official = fidelity_patch(x, yi, Mb, [k], cfg, rc, deltas=deltas, operational=False)
    column = []
    for j, (dl, s, off) in enumerate(zip(deltas, signs, official), start=1):
        actual = ((Xr[j] - Xr[0]) / (s * dl))[free]
        rel = float((actual - pred[free]).norm() / actual.norm())
        if abs(rel - off["rel_l2_error_ref"]) > 1e-9 * max(1.0, rel):
            raise RuntimeError(f"delta {dl}: relative error {rel} differs from fidelity_patch's "
                               f"{off['rel_l2_error_ref']}")
        column.append({"delta": dl, "actual": actual.numpy(), "rel_l2_error_ref": rel,
                       "sign_agreement_topk": off["sign_agreement_topk"],
                       "ref_converged": bool(cr.converged[0] and cr.converged[j])})
    return {"sweep": sweep.name, "cell": cell, "seed": seed, "patch": patch,
            "truth": truth, "observed": M[0] == 1, "reconstruction": x.numpy(),
            "hole_distance": hole_dist, "iterations": int(cert.iterations[0]),
            "solver": asdict(cfg), "record": asdict(rc),
            "rows": rows, "column_pixel": list(k), "column_distance": int(dist),
            "predicted": pred[free].numpy(), "n_free": int(free.sum()), "column": column}


def walkthrough_numbers(data: dict) -> dict:
    """The numbers the figure shows (and its JSON records): no arrays."""
    return {"sweep": data["sweep"], "cell": data["cell"], "seed": data["seed"], "patch": data["patch"],
            "solver_iterations": data["iterations"], "solver": data["solver"], "record": data["record"],
            "n_observed": int(data["observed"].sum()), "n_free": data["n_free"],
            "rows": [{k: v for k, v in r.items() if k != "row"} | {"max_abs_weight": float(np.abs(r["row"]).max())}
                     for r in data["rows"]],
            "column_pixel": data["column_pixel"], "column_distance": data["column_distance"],
            "column": [{k: v for k, v in c.items() if k != "actual"} for c in data["column"]]}


def _image(ax, img: np.ndarray, title: str, hole: np.ndarray | None = None) -> None:
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    if hole is not None:
        ax.imshow(np.where(hole, 1.0, np.nan), cmap=ListedColormap([HOLE]), vmin=0, vmax=1,
                  interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


def spread(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Label positions near ys, in the same order, at least gap apart and inside
    [lo, hi] (as far as the span allows)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = [0.0] * len(ys)
    prev = -np.inf
    for i in order:
        out[i] = max(float(ys[i]), prev + gap)
        prev = out[i]
    over = max(out) - hi
    if over > 0:
        out = [v - over for v in out]
    return [max(v, lo) for v in out]


def _callouts(ax, points: list[tuple[tuple[int, int], str]], shape: tuple[int, int]) -> None:
    """Mark pixels with a cross and label them outside the image on the nearer
    side, on leader lines, so pixels a row apart stay readable."""
    h, w = shape
    for side in ("left", "right"):
        pts = [p for p in points if (p[0][1] < w / 2) == (side == "left")]
        if not pts:
            continue
        ys = spread([r for (r, _), _ in pts], gap=0.11 * h, lo=0, hi=h - 1)
        x_text = -0.06 * w if side == "left" else w - 1 + 0.06 * w
        for ((r, c), label), yl in zip(pts, ys):
            ax.plot(c, r, marker="x", ms=3, mew=0.8, color="#0b0b0b", clip_on=False)
            ax.annotate(label, xy=(c, r), xytext=(x_text, yl), textcoords="data",
                        ha="right" if side == "left" else "left", va="center", fontsize=7,
                        annotation_clip=False,
                        arrowprops={"arrowstyle": "-", "lw": 0.5, "color": "#0b0b0b",
                                    "shrinkA": 1, "shrinkB": 2})


def draw_walkthrough(data: dict, fig_dir: Path = FIG_DIR, name: str = "record_walkthrough") -> Path:
    """Two rows of four panels. Top: the source patch, the observed patch with
    the queried pixels, CSFR's reconstruction, and predicted against measured
    column entries. Bottom: the three rows on a symmetric scale each, and the
    row weight per observed row against its distance from the hole."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH_IN, 4.15), layout="constrained")
        hole = ~data["observed"]
        _image(axes[0, 0], data["truth"], "(a) Source patch")
        _image(axes[0, 1], data["truth"] * data["observed"], "(b) Observed (grey: hole)", hole)
        _callouts(axes[0, 1], [(tuple(r["pixel"]), str(i)) for i, r in enumerate(data["rows"], start=1)]
                  + [(tuple(data["column_pixel"]), "k")], hole.shape)
        _image(axes[0, 2], data["reconstruction"], "(c) CSFR reconstruction")

        ax = axes[0, 3]
        pred = data["predicted"]
        for i, c in reversed(list(enumerate(data["column"]))):       # largest delta drawn first, beneath
            ax.scatter(pred, c["actual"], s=6, marker=MARKERS[i], facecolors="none",
                       edgecolors=SERIES[i], linewidths=0.5,
                       label=rf"$\delta={c['delta']:g}$: error {100 * c['rel_l2_error_ref']:.2g}%")
        lim = [min(pred.min(), *(c["actual"].min() for c in data["column"])),
               max(pred.max(), *(c["actual"].max() for c in data["column"]))]
        ax.plot(lim, lim, color=INK_MUTED, lw=0.6, zorder=0)
        ax.set_xlabel(r"predicted $\partial\hat x_i/\partial y_k$")
        ax.set_ylabel("measured (re-solve)")
        ax.set_title("(d) Column of pixel k")
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], loc="upper left", frameon=False, handletextpad=0.2,
                  borderaxespad=0.2, markerscale=1.5)

        for i, (r, ax) in enumerate(zip(data["rows"], axes[1, :3]), start=1):
            w = np.where(data["observed"], r["row"], np.nan)
            vmax = float(np.nanmax(np.abs(w)))
            im = ax.imshow(w, cmap=SIGNED, vmin=-vmax, vmax=vmax, interpolation="nearest")
            ax.imshow(np.where(hole, 1.0, np.nan), cmap=ListedColormap([HOLE]), vmin=0, vmax=1,
                      interpolation="nearest")
            _callouts(ax, [(tuple(r["pixel"]), str(i))], hole.shape)
            ax.set_xticks([])
            ax.set_yticks([])
            pr, pc = r["pixel"]
            ax.set_title(f"({'efg'[i - 1]}) Row of pixel {i} ({pr}, {pc})")
            cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.06, pad=0.02)
            cb.ax.tick_params(labelsize=7)
            defect = r["affine_defect"]
            cb.set_label(f"CG {r['cg_iters']} it., residual {sci(r['cg_residual'])}\n"
                         + (rf"$1-\sum w$ = {sci(defect)}" if defect is not None else "a hole pixel at a bound")
                         + f", support {r['support']}", fontsize=7, labelpad=2)

        ax = axes[1, 3]
        dist = data["hole_distance"]
        depth = np.arange(1, int(dist[data["observed"]].max()) + 1)
        for i, r in enumerate(data["rows"]):
            mass = [float(np.abs(r["row"][(dist == d) & data["observed"]]).sum()) for d in depth]
            ax.semilogy(depth, mass, marker=MARKERS[i], ms=3, lw=1.0, color=SERIES[i], label=f"pixel {i + 1}")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * (hi / lo) ** 0.35)          # headroom for the legend row
        ax.set_xlabel("distance from the hole (pixels)")
        ax.set_ylabel(r"$\sum |w|$ at that distance")
        ax.set_title("(h) Reach of the rows")
        ax.legend(loc="upper center", ncol=3, frameon=False, handletextpad=0.3, columnspacing=0.8,
                  handlelength=1.5, borderaxespad=0.1)
        for a in (axes[0, 3], axes[1, 3]):
            a.spines[["top", "right"]].set_visible(False)
            a.grid(True, color="#e4e3df", lw=0.4)
            a.set_axisbelow(True)
        return _save(fig, name, fig_dir)


def record_walkthrough(fig_dir: Path = FIG_DIR, data_dir: Path = DATA_DIR, **kw) -> Path | None:
    data = walkthrough_data(**kw)
    if data is None:
        return None
    _write_json(data_dir / "record_walkthrough.json", walkthrough_numbers(data))
    return draw_walkthrough(data, fig_dir)


# ------------------------------------------------------------ record comparison

CMP_CELL, CMP_SEED, CMP_PATCH = "CF2_L3", 0, 0      # the first patch of the cell, as in the walkthrough
CMP_N_PATCHES = 10                                    # run_sensitivity_fidelity --patches (default)
# (method, record, panel title): the records of one observed pixel, as records_compare.csv names them
CMP_RECORDS = (
    ("csfr", "implicit_function", "CSFR"),
    ("bilinear", "exact_barycentric", "Linear interp., exact"),
    ("inpaint_telea", "finite_difference_delta1", r"Telea, $\delta=1$"),
    ("inpaint_telea", "finite_difference_delta4", r"Telea, $\delta=4$"),
    ("inpaint_ns", "finite_difference_delta1", r"Navier-Stokes, $\delta=1$"),
    ("inpaint_ns", "finite_difference_delta4", r"Navier-Stokes, $\delta=4$"),
)
CMP_STATS = ("l1_norm", "max_abs", "support", "mean_distance")
CMP_LINTHRESH = 1e-3            # the maps are linear below this fraction of their largest entry


def comparison_columns(y: np.ndarray, M: np.ndarray, patch: int, k: tuple[int, int]) -> dict:
    """The columns of observed pixel k of one patch, as records_unit in
    scripts/run_sensitivity_fidelity.py computes them: the batch is solved
    together with the default configuration, then CSFR's implicit-function
    column, the exact barycentric column of linear interpolation, and
    finite-difference columns of Telea and Navier-Stokes at delta 1 and 4.
    records_unit computes every query of a cell at once, and its file cannot
    change without invalidating the saved units, so these lines repeat it;
    comparison_data checks the result against the saved row. Keyed by
    (method, record)."""
    cfg, rc = SolverConfig(), RecordConfig()
    X, _ = solve(torch.from_numpy(y), torch.from_numpy(M), cfg)
    Mb = M[patch] == 1
    col, _ = sensitivity_column(X[patch], torch.from_numpy(y[patch]), torch.from_numpy(Mb), k, cfg, rc)
    exact = np.zeros(Mb.shape)
    for p, entries in _fid.bilinear_weights(M[patch]).items():
        for q, wt in entries:
            if q == k:
                exact[p] = wt
    out = {("csfr", "implicit_function"): col.numpy(), ("bilinear", "exact_barycentric"): exact}
    y1, M1 = y[patch:patch + 1].astype(np.float32), M[patch:patch + 1]
    for name in ("inpaint_telea", "inpaint_ns"):
        fn = _fid.BASELINES[name]
        for dl in (1.0, 4.0):
            out[name, f"finite_difference_delta{dl:g}"] = _fid.finite_difference_column(
                lambda a, b, fn=fn: fn(a, b), y1, M1, k, dl)
    return out


def comparison_data(sweep: Path = ROOT / "results" / "sweep_v2_govdocs1",
                    saved: Path = ROOT / "results" / "sensitivity_fidelity" / "records_compare.csv",
                    cell: str = CMP_CELL, seed: int = CMP_SEED, patch: int = CMP_PATCH,
                    n_patches: int = CMP_N_PATCHES) -> dict | None:
    """The records of the observed pixel at distance 1 from the hole of one patch,
    recomputed and checked against the row the record comparison saved for it, so
    the figure shows the records Table RECORDS_CMP summarises."""
    d = sweep / cell / f"seed{seed}"
    if not saved.exists() or not all((d / f).exists() for f in ("y.npy", "mask.npy")):
        return None
    y, M, _, _ = _fid._cell_inputs(sweep, cell, seed, n_patches)
    Mb = M[patch] == 1
    dist, k = observed_queries(Mb)[0]
    if dist != 1:
        raise RuntimeError(f"{d}: patch {patch} has no observed pixel at distance 1 from the hole")
    cols = comparison_columns(y, M, patch, k)
    rows = {(r["method"], r["record"]): r for r in _fid_rows(saved)
            if r["cell"] == cell and int(r["patch"]) == patch and int(r["query_distance"]) == dist}
    records = []
    for method, record, title in CMP_RECORDS:
        stats = _fid._record_stats(cols[method, record], k, ~Mb)
        row = rows.get((method, record))
        if row is None:
            raise RuntimeError(f"{saved.name}: no {method} {record} row for {cell} patch {patch}")
        for key in CMP_STATS:
            a, b = float(stats[key]), float(row[key])
            if not (np.isclose(a, b, rtol=1e-6, atol=1e-9) or (np.isnan(a) and np.isnan(b))):
                raise RuntimeError(f"{method} {record}: {key} {a} differs from the saved {b}")
        records.append({"method": method, "record": record, "title": title, "column": cols[method, record],
                        **{key: float(stats[key]) for key in CMP_STATS},
                        "components_reached": components_reached(cols[method, record], ~Mb)})
    return {"sweep": sweep.name, "cell": cell, "seed": seed, "patch": patch, "query_pixel": list(k),
            "query_distance": int(dist), "observed": Mb, "y": y[patch], "records": records,
            "n_hole_components": int(label(~Mb, structure=np.ones((3, 3)))[1])}


def components_reached(column: np.ndarray, hole: np.ndarray) -> int:
    """How many connected parts of the hole (8-connected) hold an entry of the
    column above the support threshold of the record comparison (1e-6 of the
    largest |entry|)."""
    a = np.abs(np.where(hole, column, 0.0))
    if a.max() == 0:
        return 0
    parts, _ = label(hole, structure=np.ones((3, 3)))
    return len(np.unique(parts[a > 1e-6 * a.max()]))


def _fid_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def comparison_numbers(data: dict) -> dict:
    return {k: data[k] for k in ("sweep", "cell", "seed", "patch", "query_pixel", "query_distance",
                                 "n_hole_components")} | {
        "n_hole": int((~data["observed"]).sum()),
        "records": [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()
                     if k != "column"} for r in data["records"]]}


def reach(column: np.ndarray, k: tuple[int, int], hole: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """sum |column| over the hole pixels at each Chebyshev distance from k."""
    rr, cc = np.nonzero(hole)
    d = np.maximum(np.abs(rr - k[0]), np.abs(cc - k[1]))
    a = np.abs(column[rr, cc])
    ds = np.arange(1, int(d.max()) + 1)
    return ds, np.array([a[d == x].sum() for x in ds])


def draw_comparison(data: dict, fig_dir: Path = FIG_DIR, name: str = "record_comparison") -> Path:
    """Two rows of four panels. Top: the observed patch with the queried pixel k,
    the CSFR column and the exact column of linear interpolation, and how the
    weight of those two columns falls off with distance from k. Bottom: the
    finite-difference columns of Telea and Navier-Stokes at delta 1 and 4. Each
    column is on its own symmetric logarithmic scale over the hole, linear below
    CMP_LINTHRESH of its largest entry, so that entries a hundred times smaller
    than the largest stay visible; observed pixels are white."""
    hole = ~data["observed"]
    k = tuple(data["query_pixel"])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH_IN, 4.15), layout="constrained")
        _image(axes[0, 0], data["y"], "(a) Observed (grey: hole)", hole)
        _callouts(axes[0, 0], [(k, "k")], hole.shape)
        maps = [axes[0, 1], axes[0, 2], *axes[1, :]]
        for i, (r, ax) in enumerate(zip(data["records"], maps)):
            c = np.where(hole, r["column"], np.nan)
            vmax = float(np.nanmax(np.abs(c))) or 1.0
            norm = SymLogNorm(linthresh=CMP_LINTHRESH * vmax, linscale=0.5, vmin=-vmax, vmax=vmax, base=10)
            im = ax.imshow(c, cmap=SIGNED, norm=norm, interpolation="nearest")
            ax.contour(hole.astype(float), levels=[0.5], colors=INK_MUTED, linewidths=0.4)
            _callouts(ax, [(k, "k")], hole.shape)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"({'bcefgh'[i]}) {r['title']}")
            if r["l1_norm"] == 0:
                ax.text(0.5, 0.5, "zero: output\nunchanged", transform=ax.transAxes, ha="center",
                        va="center", fontsize=7, color=INK_MUTED,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
            cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.06, pad=0.02)
            cb.set_ticks([-vmax, -1e-2 * vmax, 0.0, 1e-2 * vmax, vmax],
                         labels=["−1", r"$-10^{-2}$", "0", r"$10^{-2}$", "1"])
            cb.ax.tick_params(labelsize=7)
            scale = f"c / {r['max_abs']:.2g}" if r["max_abs"] > 0 else "c = 0"
            cb.set_label(rf"{scale};  $\ell_1$ {r['l1_norm']:.3g}, support {r['support']:.0f}",
                         fontsize=7, labelpad=2)

        ax = axes[0, 3]
        for i, r in enumerate(data["records"][:2]):
            ds, mass = reach(r["column"], k, hole)
            keep = mass > 0
            ax.semilogy(ds[keep], mass[keep], marker=MARKERS[i], ms=3, lw=1.0, color=SERIES[i],
                        label=r["title"])
        ax.set_xlabel("distance from k (pixels)")
        ax.set_ylabel(r"$\sum |c|$ at that distance")
        ax.set_title("(d) Reach of the columns")
        ax.legend(loc="lower right", frameon=False, handletextpad=0.3, handlelength=1.5, borderaxespad=0.1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, color="#e4e3df", lw=0.4)
        ax.set_axisbelow(True)
        return _save(fig, name, fig_dir)


def record_comparison(fig_dir: Path = FIG_DIR, data_dir: Path = DATA_DIR, **kw) -> Path | None:
    data = comparison_data(**kw)
    if data is None:
        return None
    _write_json(data_dir / "record_comparison.json", comparison_numbers(data))
    return draw_comparison(data, fig_dir)


# ------------------------------------------------------------ accuracy by family and level

_tspec = importlib.util.spec_from_file_location("_tables", ROOT / "scripts" / "render_tables_v2.py")
_tables = importlib.util.module_from_spec(_tspec)
_tspec.loader.exec_module(_tables)

ACC_LEVELS = ("L1", "L2", "L3", "L4", "L5")
ACC_FAMILY_TITLES = {"CF1": "CF1 (scattered)", "CF2": "CF2 (burst)", "CF3": "CF3 (contiguous, top)",
                     "CF4": "CF4 (contiguous, bottom)"}
# the three comparisons of each cell: (key, legend label, colour slot, marker, filled)
ACC_SERIES = (("best", "strongest classical method", 0, "o", True),
              ("capfree", "same method, patches not at the cap", 0, "o", False),
              ("lama", "LaMa", 1, "s", True))


def _diff(row: dict, suffix: str = "") -> dict | None:
    if row is None or row.get(f"diff_mean{suffix}", "") == "":
        return None
    return {"diff": float(row[f"diff_mean{suffix}"]), "lo": float(row[f"ci_cluster_lo{suffix}"]),
            "hi": float(row[f"ci_cluster_hi{suffix}"])}


def accuracy_data(results: Path = ROOT / "results", metric: str = "psnr_hole") -> dict | None:
    """Per corpus, family and level, CSFR's mean hole PSNR minus that of the
    strongest classical method of the cell (as Tables PAIRED_V2 and EXTERNAL_V2
    name it, through render_tables_v2.cell_comparison), the same on the patches
    that no method reconstructs to the cap, and minus LaMa's; each with its
    interval over source images. None until every corpus has its statistics."""
    out = {}
    for sweep, name in _tables.CAP_MECHANISM_CORPORA:
        rows = _tables._csv(results / sweep / "stats" / "paired_tests.csv")
        if rows is None:
            return None
        cells = {}
        for fam in _tables.FAMILIES:
            for lv in ACC_LEVELS:
                c = _tables.cell_comparison(rows, fam, lv, metric, sweep)
                cells[f"{fam}_{lv}"] = {"method": c["best"]["method"], "best": _diff(c["best"]),
                                        "capfree": _diff(c["best"], "_capfree"), "lama": _diff(c["ext"])}
        out[name] = cells
    return {"metric": metric, "corpora": out}


def draw_accuracy(data: dict, fig_dir: Path = FIG_DIR, name: str = "accuracy_by_level") -> Path:
    """One row per corpus and one column per family: the three differences of
    each level with their intervals, dodged so the intervals do not overlap,
    and a line at zero (parity). No line joins the levels: the strongest
    classical method can differ from one level to the next. Rows share a
    y-scale, so the families of a corpus can be compared."""
    corpora = list(data["corpora"])
    fams = list(ACC_FAMILY_TITLES)
    x = np.arange(len(ACC_LEVELS))
    dodge = {"best": -0.18, "capfree": 0.0, "lama": 0.18}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(corpora), len(fams), figsize=(TEXT_WIDTH_IN, 4.6), sharey="row",
                                 layout="constrained")
        for i, corpus in enumerate(corpora):
            for j, fam in enumerate(fams):
                ax = axes[i, j]
                ax.axhline(0.0, color=INK_MUTED, lw=0.6, zorder=0)
                for key, label, slot, marker, filled in ACC_SERIES:
                    pts = [(x[k] + dodge[key], data["corpora"][corpus][f"{fam}_{lv}"][key])
                           for k, lv in enumerate(ACC_LEVELS)]
                    pts = [(xx, d) for xx, d in pts if d is not None]
                    if not pts:
                        continue
                    xs = [p[0] for p in pts]
                    ys = [p[1]["diff"] for p in pts]
                    err = [[p[1]["diff"] - p[1]["lo"] for p in pts], [p[1]["hi"] - p[1]["diff"] for p in pts]]
                    ax.errorbar(xs, ys, yerr=err, fmt=marker, ms=3.2, lw=0.8, capsize=0, color=SERIES[slot],
                                mfc=SERIES[slot] if filled else "white", mec=SERIES[slot], mew=0.8,
                                ls="none", label=label)
                ax.set_xticks(x, ACC_LEVELS)
                ax.set_xlim(-0.5, len(ACC_LEVELS) - 0.5)
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(True, axis="y", color="#e4e3df", lw=0.4)
                ax.set_axisbelow(True)
                if i == 0:
                    ax.set_title(ACC_FAMILY_TITLES[fam])
                if j == 0:
                    ax.set_ylabel(f"{corpus}\nCSFR minus method (dB)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, handletextpad=0.4,
                   columnspacing=1.5)
        return _save(fig, name, fig_dir)


def accuracy_by_level(fig_dir: Path = FIG_DIR, data_dir: Path = DATA_DIR, **kw) -> Path | None:
    data = accuracy_data(**kw)
    if data is None:
        return None
    _write_json(data_dir / "accuracy_by_level.json", data)
    return draw_accuracy(data, fig_dir)


# ------------------------------------------------------------ method overview

def overview_data(sweep: Path = ROOT / "results" / "sweep_v2_govdocs1", cell: str = WALK_CELL,
                  seed: int = WALK_SEED, patch: int = WALK_PATCH) -> dict | None:
    """The patch of the walkthrough, re-solved and checked against the sweep, and
    the record of its first queried pixel (distance 1 from the observed region),
    for the thumbnails of the overview."""
    d = sweep / cell / f"seed{seed}"
    if not all((d / f).exists() for f in SAVED_CELL):
        return None
    y, M, X, cert, cfg = resolve_saved(d, patch)
    Mb = M[0] == 1
    q = imputed_queries(Mb)[0]
    w, info = sensitivity_row(X[0].to(torch.float64), torch.from_numpy(y[0]).to(torch.float64),
                              torch.from_numpy(Mb), q, cfg, RecordConfig())
    return {"sweep": sweep.name, "cell": cell, "seed": seed, "patch": patch, "observed": Mb, "y": y[0],
            "reconstruction": X[0].numpy(), "row_pixel": list(q), "row": w.numpy(),
            "iterations": int(cert.iterations[0]), "gap": float(cert.gap[0]),
            "row_support": int(info["support"])}


def overview_numbers(data: dict) -> dict:
    return {k: data[k] for k in ("sweep", "cell", "seed", "patch", "row_pixel", "iterations", "gap",
                                 "row_support")}


def _box(fig, x0: float, x1: float, title: str, lines: list[str] = (), y0: float = 0.06,
         y1: float = 0.94) -> None:
    """A rounded box between figure fractions x0 and x1, beneath every axes, with
    a title and lines of text."""
    fig.patches.append(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, facecolor="#f7f6f3", edgecolor=INK_MUTED,
                                      linewidth=0.6, zorder=-10))
    fig.text((x0 + x1) / 2, y1 - 0.05, title, ha="center", va="top", fontsize=8, weight="bold")
    if lines:
        fig.text(x0 + 0.012, y1 - 0.2, "\n".join(lines), ha="left", va="top", fontsize=7, linespacing=1.6)


def _arrow(fig, x0: float, x1: float, y: float = 0.5) -> None:
    fig.add_artist(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=7, color=INK_MUTED, linewidth=0.8))


# x extents (inches) of the five stages of the overview, left to right, within
# TEXT_WIDTH_IN with 0.18 in between stages for the arrows
OVERVIEW_X = {"observed": (0.04, 0.94), "problem": (1.12, 2.98), "solver": (3.16, 4.52),
              "reconstruction": (4.70, 5.60), "record": (5.78, 6.95)}


def draw_overview(data: dict, fig_dir: Path = FIG_DIR, name: str = "method_overview") -> Path:
    """Left to right: the observed patch, the problem CSFR solves (three penalty
    terms, two hard constraints), the solver and its certificate, the
    reconstruction, and the record of one imputed pixel (its row over the
    observed pixels, as in the walkthrough)."""
    W, H = TEXT_WIDTH_IN, 1.75
    if max(b for _, b in OVERVIEW_X.values()) > W:
        raise ValueError(f"OVERVIEW_X reaches past the figure width {W:.2f} in")
    hole = ~data["observed"]
    X = {k: (a / W, b / W) for k, (a, b) in OVERVIEW_X.items()}
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(W, H))

        def thumb(stage: str, title: str, below: str, size_in: float = 0.9):
            x0, x1 = OVERVIEW_X[stage]
            left = (x0 + x1) / 2 - size_in / 2
            ax = fig.add_axes((left / W, (H - size_in) / 2 / H, size_in / W, size_in / H))
            ax.set_xticks([])
            ax.set_yticks([])
            mid = (x0 + x1) / 2 / W
            fig.text(mid, (H + size_in) / 2 / H + 0.04, title, ha="center", va="bottom", fontsize=8,
                     weight="bold")
            fig.text(mid, (H - size_in) / 2 / H - 0.04, below, ha="center", va="top", fontsize=7,
                     linespacing=1.4)
            return ax

        _image(thumb("observed", "Observed", r"$Y_{\Omega}$; grey: hole"), data["y"], "", hole)
        _box(fig, *X["problem"], "Problem", [
            r"minimise $J(X)$, the sum of",
            r"   DCT sparsity, weight $\lambda_{\ell_1}$",
            r"   C2 continuity (TV), weight $\lambda_{\mathrm{TV}}$",
            r"   C4 frequency coherence, weight $\lambda_{\mathrm{FC}}$",
            "subject to the hard constraints",
            r"   C1  $X_{\Omega} = Y_{\Omega}$",
            r"   C3  $0 \leq X \leq 255$"])
        _box(fig, *X["solver"], "Solver", [
            "projected FISTA with",
            "adaptive restart; every",
            "iterate satisfies C1, C3",
            r"gap $G(X) \geq J(X) - J(X^{\star})$",
            r"stops at $G \leq \mathrm{tol}$",
            "certificate: gap,",
            "iterations, converged"])
        _image(thumb("reconstruction", "Reconstruction", r"$X^{\star}$, the unique" + "\nminimiser"),
               data["reconstruction"], "")

        x0, x1 = X["record"]
        _box(fig, x0, x1, "Record")
        fig.text((x0 + x1) / 2, 0.76, r"$\partial X^{\star}_{F} / \partial Y_{\Omega}$", ha="center",
                 va="center", fontsize=7)
        size = 0.6
        ax = fig.add_axes(((x0 + x1) / 2 - size / 2 / W, 0.31, size / W, size / H))
        w = np.where(data["observed"], data["row"], np.nan)
        vmax = float(np.nanmax(np.abs(w)))
        ax.imshow(w, cmap=SIGNED, interpolation="nearest",
                  norm=SymLogNorm(linthresh=CMP_LINTHRESH * vmax, linscale=0.5, vmin=-vmax, vmax=vmax, base=10))
        ax.imshow(np.where(hole, 1.0, np.nan), cmap=ListedColormap([HOLE]), vmin=0, vmax=1,
                  interpolation="nearest")
        r, c = data["row_pixel"]
        ax.plot(c, r, marker="x", ms=2.5, mew=0.7, color="#0b0b0b", clip_on=False)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.text((x0 + x1) / 2, 0.27, "row of the marked pixel;\nchecked by re-solves", ha="center",
                 va="top", fontsize=7, linespacing=1.4)

        stages = list(OVERVIEW_X.values())
        for (_, a), (b, _) in zip(stages, stages[1:]):
            _arrow(fig, (a + 0.02) / W, (b - 0.02) / W)
        return _save(fig, name, fig_dir)


def method_overview(fig_dir: Path = FIG_DIR, data_dir: Path = DATA_DIR, **kw) -> Path | None:
    data = overview_data(**kw)
    if data is None:
        return None
    _write_json(data_dir / "method_overview.json", overview_numbers(data))
    return draw_overview(data, fig_dir)


# ------------------------------------------------------------ solver convergence

CONV_CELL = "CF2_L5"                 # run_solver_comparison --trace-cell (default); its seed 0
CONV_SERIES = {"adam": ("Adam (released solver)", 1, "s"), "fista": ("convergent solver", 0, "o")}
CONV_LOSS_TICKS = (1, 2, 5, 10, 20, 50)


def pow10(x: float) -> str:
    """1e-06 -> $10^{-6}$ in mathtext; anything else as sci()."""
    m, e = f"{x:.0e}".split("e")
    return f"$10^{{{int(e)}}}$" if m == "1" and float(f"{x:.0e}") == x else sci(x)


def convergence_data(d: Path = ROOT / "results" / "solver_comparison", cell: str = CONV_CELL) -> dict | None:
    """The convergence trace of one cell: hole PSNR of both solvers at each
    traced iteration, Adam's own (released) loss and the convergent solver's
    largest Frank-Wolfe gap over the patches, with the released budget and the
    default gap tolerance. None until the solver comparison has run."""
    trace = _tables._csv(d / f"trace_{cell}.csv")
    summ = _tables._csv(d / "quality_vs_compute.csv")
    if trace is None or summ is None:
        return None
    budget = {float(r["iterations_median"]) for r in summ if r["arm"] == "adam600_released"}
    if len(budget) != 1:
        raise ValueError(f"released budget not unique: {sorted(budget)}")
    pts = {arm: [r for r in trace if r["arm"] == arm] for arm in CONV_SERIES}
    return {"cell": cell, "seed": 0, "budget": int(budget.pop()), "tol": SolverConfig().tol,
            "adam": [{"iter": int(r["iter"]), "psnr_hole": float(r["psnr_hole"]), "loss": float(r["objective"])}
                     for r in pts["adam"]],
            "fista": [{"iter": int(r["iter"]), "psnr_hole": float(r["psnr_hole"]), "gap": float(r["gap_max"])}
                      for r in pts["fista"]]}


def _conv_axis(ax, ylabel: str, xticks: list[int]) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color="#e4e3df", lw=0.4)
    ax.set_axisbelow(True)


def draw_convergence(data: dict, fig_dir: Path = FIG_DIR, name: str = "solver_convergence") -> Path:
    """Three panels over the same iteration axis (log), one quantity each, so no
    panel needs a second y-scale: (a) hole PSNR of both solvers, (b) Adam's own
    loss, (c) the convergent solver's gap (log) against the default tolerance.
    The released budget is marked where Adam is drawn."""
    adam, fista = data["adam"], data["fista"]
    xticks = [adam[0]["iter"], 100, data["budget"], 4 * data["budget"]]       # the budgets of Table SOLVER_CMP
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 1, figsize=(COLUMN_WIDTH_IN, 4.2), sharex=True, layout="constrained")
        for arm, rows in (("adam", adam), ("fista", fista)):
            label, slot, marker = CONV_SERIES[arm]
            axes[0].plot([r["iter"] for r in rows], [r["psnr_hole"] for r in rows], marker=marker, ms=3.2,
                         lw=1.0, color=SERIES[slot], mfc=SERIES[slot], mec="white", mew=0.5, label=label)
        _conv_axis(axes[0], "Hole PSNR (dB)", xticks)
        axes[0].legend(loc="lower right", frameon=False, handletextpad=0.4)
        axes[0].set_title("(a) Quality of the iterate", loc="left")

        _, slot, marker = CONV_SERIES["adam"]
        loss = [r["loss"] for r in adam]
        axes[1].plot([r["iter"] for r in adam], loss, marker=marker, ms=3.2, lw=1.0, color=SERIES[slot],
                     mfc=SERIES[slot], mec="white", mew=0.5)
        low = adam[loss.index(min(loss))]
        axes[1].set_yscale("log")
        axes[1].set_ylim(0.4 * min(loss), 1.4 * max(loss))   # room for the label
        axes[1].yaxis.set_major_locator(FixedLocator(CONV_LOSS_TICKS))
        axes[1].yaxis.set_major_formatter(ScalarFormatter())
        axes[1].yaxis.set_minor_formatter(NullFormatter())
        axes[1].annotate(f"lowest at {low['iter']}", (low["iter"], low["loss"]), xytext=(2, -5),
                         textcoords="offset points", ha="left", va="top", fontsize=7, color=INK_MUTED)
        _conv_axis(axes[1], "Released loss", xticks)
        axes[1].set_title("(b) Adam: its own loss", loc="left")

        _, slot, marker = CONV_SERIES["fista"]
        axes[2].plot([r["iter"] for r in fista], [r["gap"] for r in fista], marker=marker, ms=3.2, lw=1.0,
                     color=SERIES[slot], mfc=SERIES[slot], mec="white", mew=0.5)
        axes[2].axhline(data["tol"], color=INK_MUTED, lw=0.6, ls="--")
        axes[2].text(adam[0]["iter"], data["tol"], f"default tolerance {pow10(data['tol'])}", fontsize=7,
                     color=INK_MUTED, va="bottom")
        axes[2].set_yscale("log")
        _conv_axis(axes[2], "Largest gap", xticks)
        axes[2].set_title("(c) Convergent solver: Frank–Wolfe gap", loc="left")
        axes[2].set_xlabel("Iterations")

        for ax in axes[:2]:
            ax.axvline(data["budget"], color=INK_MUTED, lw=0.6, ls=":")
        axes[0].text(data["budget"], axes[0].get_ylim()[0], "released budget ", fontsize=7, color=INK_MUTED,
                     va="bottom", ha="right")
        return _save(fig, name, fig_dir)


def solver_convergence(fig_dir: Path = FIG_DIR, data_dir: Path = DATA_DIR, **kw) -> Path | None:
    data = convergence_data(**kw)
    if data is None:
        return None
    _write_json(data_dir / "solver_convergence.json", data)
    return draw_convergence(data, fig_dir)


# ------------------------------------------------------------ byte-corrupted JPEG examples

JPEG_DIR = ROOT / "results" / "jpeg_corruption"
JPEG_CONFIG = ROOT / "configs" / "jpeg_corruption.yaml"
# fixed by content, not by results: the first file of the manifest that shows no
# person (files 0 and 1 show people; 2 is a landscape), repeat 0, one row per
# corruption kind, reconstructed with the oracle mask. Not the offset mask: when
# the damage starts near the top of the crop it marks every pixel missing (file
# 2 under an overwritten run and a flipped byte), and every panel would be black.
JPEG_EX_FILE, JPEG_EX_REPEAT, JPEG_EX_MASK = 2, 0, "oracle"
JPEG_EX_KINDS = (("truncate", "Truncation"), ("overwrite", "Overwritten run"), ("flip", "Flipped byte"))
JPEG_EX_MASKS = (("oracle", "Oracle mask"), ("decoder", "Decoder mask"), ("offset", "Offset mask"))
JPEG_EX_METHODS = (("csfr", "CSFR"), ("lama", "LaMa"))
# mask panels: kept, marked missing, and lost (oracle) but marked observed
MASK_COLOURS = ListedColormap(["#ffffff", "#b7b6b2", SERIES[1]])


def _jpeg_driver():
    spec = importlib.util.spec_from_file_location("_jpeg_drv", ROOT / "scripts" / "run_jpeg_corruption.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def jpeg_examples_data(d: Path = JPEG_DIR, config: Path = JPEG_CONFIG) -> dict | None:
    """The example cases of the byte-corruption experiment, or None until each
    has its CSFR and LaMa outputs under JPEG_EX_MASK, both scored. Each case is
    rebuilt from the source file with the driver's own build_case and seed, and
    refused unless that reproduces the saved clean decode and the input (y,
    mask) of every condition, so the panels show what the methods were given.
    A case the driver ran without visible damage has no conditions and cannot be
    an example."""
    import yaml
    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    rec = json.loads((ROOT / cfg["manifest"]).read_text(encoding="utf-8"))["files"][JPEG_EX_FILE]
    stem = Path(rec["file"]).stem
    cdirs = {kind: d / "cases" / f"{stem}_{kind}_r{JPEG_EX_REPEAT}" for kind, _ in JPEG_EX_KINDS}
    scored = {}
    for kind, cdir in cdirs.items():
        if not (cdir / "case.json").exists():
            return None
        if not (cdir / "oracle").exists():
            raise ValueError(f"{cdir.name}: no visible damage, so it cannot be an example")
        mpath = cdir / JPEG_EX_MASK / "metrics.json"
        if not mpath.exists():
            return None
        methods = json.loads(mpath.read_text(encoding="utf-8"))["methods"]
        if any(methods.get(m, {}).get("status") != "done" for m, _ in JPEG_EX_METHODS):
            return None
        scored[kind] = {m: float(methods[m]["psnr_hole"]) for m, _ in JPEG_EX_METHODS}

    drv = _jpeg_driver()
    raw = (ROOT / cfg["src_dir"] / rec["file"]).read_bytes()
    rows = []
    for kind, cdir in cdirs.items():
        rng = np.random.default_rng([cfg["seed"], JPEG_EX_FILE, drv.KIND_INDEX[kind], JPEG_EX_REPEAT])
        c = drv.build_case(raw, kind, rng, cfg["max_side"], cfg["offset_margin_rows"])
        if not np.array_equal(c["clean"].astype(np.uint8), np.load(cdir / "clean.npy")):
            raise ValueError(f"{cdir.name}: the saved clean decode is not the case's")
        for cond, _ in JPEG_EX_MASKS:
            M = c["masks"][cond]
            if not (np.array_equal(np.load(cdir / cond / "mask.npy")[0], M.astype(np.float32))
                    and np.array_equal(np.load(cdir / cond / "y.npy")[0], (c["decoded"] * M).astype(np.float32))):
                raise ValueError(f"{cdir.name}/{cond}: the saved input is not the case's decode and mask")
        rows.append({"kind": kind, "case": cdir.name, "clean": c["clean"], "decoded": c["decoded"],
                     "masks": {cond: c["masks"][cond] for cond, _ in JPEG_EX_MASKS},
                     "mask_errors": {cond: mask_errors(c["masks"][cond], c["masks"]["oracle"])
                                     for cond, _ in JPEG_EX_MASKS},
                     "outputs": {m: np.load(cdir / JPEG_EX_MASK / f"x_hat_{m}.npy")[0] for m, _ in JPEG_EX_METHODS},
                     "psnr_hole": scored[kind], "scan_frac": c["meta"]["scan_frac"]})
    return {"file": rec["file"], "repeat": JPEG_EX_REPEAT, "mask": JPEG_EX_MASK, "rows": rows}


def jpeg_examples_numbers(data: dict) -> dict:
    return {"file": data["file"], "repeat": data["repeat"], "mask": data["mask"],
            "rows": [{"kind": r["kind"], "case": r["case"], "scan_frac": r["scan_frac"],
                      "psnr_hole": r["psnr_hole"], "masks": r["mask_errors"]} for r in data["rows"]]}


def _mask_panel(ax, M: np.ndarray, M_oracle: np.ndarray) -> None:
    code = np.where(M == 0, 1, np.where(M_oracle == 0, 2, 0))
    ax.imshow(code, cmap=MASK_COLOURS, vmin=0, vmax=2, interpolation="nearest")


def draw_jpeg_examples(data: dict, fig_dir: Path = FIG_DIR, name: str = "jpeg_examples") -> Path:
    """One row per corruption kind: the clean and the corrupted decode, the three
    masks (grey: marked missing; orange: lost but marked observed), and the CSFR
    and LaMa reconstructions with JPEG_EX_MASK, each with its hole PSNR."""
    rows = data["rows"]
    h, w = rows[0]["clean"].shape
    ncol = 2 + len(JPEG_EX_MASKS) + len(JPEG_EX_METHODS)
    panel = TEXT_WIDTH_IN / ncol
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(rows), ncol, figsize=(TEXT_WIDTH_IN, len(rows) * (panel * h / w + 0.3) + 0.2),
                                 layout="constrained", squeeze=False)
        mask_name = dict(JPEG_EX_MASKS)[data["mask"]].split()[0].lower()
        titles = (["Clean decode", "Corrupted decode"] + [t for _, t in JPEG_EX_MASKS]
                  + [f"{t} ({mask_name})" for _, t in JPEG_EX_METHODS])
        for i, (r, (_, kname)) in enumerate(zip(rows, JPEG_EX_KINDS)):
            ax = axes[i]
            for j, img in enumerate((r["clean"], r["decoded"])):
                ax[j].imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            for j, (cond, _) in enumerate(JPEG_EX_MASKS, start=2):
                _mask_panel(ax[j], r["masks"][cond], r["masks"]["oracle"])
                e = r["mask_errors"][cond]
                ax[j].set_xlabel(f"missing {100 * e['missing_frac']:.1f}%\nFP {100 * e['false_pos_frac']:.1f}%",
                                 fontsize=7, labelpad=2)
            for j, (m, _) in enumerate(JPEG_EX_METHODS, start=2 + len(JPEG_EX_MASKS)):
                ax[j].imshow(r["outputs"][m], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                ax[j].set_xlabel(f"hole PSNR {r['psnr_hole'][m]:.2f} dB", fontsize=7, labelpad=2)
            for j, a in enumerate(ax):
                a.set_xticks([])
                a.set_yticks([])
                for s in a.spines.values():
                    s.set_linewidth(0.4)
                if i == 0:
                    a.set_title(titles[j])
            ax[0].set_ylabel(kname)
        return _save(fig, name, fig_dir)


def jpeg_examples(fig_dir: Path = FIG_DIR, data_dir: Path = DATA_DIR, **kw) -> Path | None:
    data = jpeg_examples_data(**kw)
    if data is None:
        return None
    _write_json(data_dir / "jpeg_examples.json", jpeg_examples_numbers(data))
    return draw_jpeg_examples(data, fig_dir)


# ------------------------------------------------------------ accuracy-coverage curves (downstream)

COV_DIR = ROOT / "results" / "downstream_v2" / "stats"
COV_CONFIG = ROOT / "configs" / "downstream_v2_cnn.yaml"
COV_LEVELS = ("L1", "L3", "L5")
COV_CLASSIFIERS = (("cnn", "CNN"), ("resnet", "ResNet"))
COV_NOT_CLASSICAL = ("zero_fill", "csfr", "csfr_tv_only", "lama")   # the floor, CSFR and its arm, the external model
COV_OTHER = "#c9c7c2"                # every method not highlighted


def _method_name(m: str) -> str:
    """The table name of a downstream method, as plain text."""
    names = dict((*_tables.METHOD_ORDER, _tables.FLOOR))
    return names[_tables.DOWNSTREAM_ALIAS.get(m, m)].replace("\\ ", " ").replace("--", "–")


def accuracy_coverage_data(d: Path = COV_DIR, config: Path = COV_CONFIG) -> dict | None:
    """The accuracy-coverage curves of run_downstream_stats_v2.py (coverage.csv)
    that the figure draws: per classifier, the clean images (family "clean") and
    each level pooled over the four families (family "all"), for every method of
    the downstream config; and per panel the strongest classical method, the one
    with the highest accuracy at full coverage. None until the file exists; a
    file without one of these curves is refused."""
    import yaml
    path = d / "coverage.csv"
    if not path.exists():
        return None
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    curves: dict[tuple[str, str, str], list[tuple[float, float, float]]] = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            panel = {"clean": "clean", "all": r["level"]}.get(r["family"])
            if panel is not None:
                curves.setdefault((r["classifier"], panel, r["method"]), []).append(
                    (float(r["coverage_target"]), float(r["coverage"]), float(r["accuracy"])))
    need = [(c, "clean", "clean") for c, _ in COV_CLASSIFIERS] + \
           [(c, lvl, m) for c, _ in COV_CLASSIFIERS for lvl in COV_LEVELS for m in cfg["methods"]]
    missing = [k for k in need if k not in curves]
    if missing:
        raise ValueError(f"{path} lacks {len(missing)} accuracy-coverage curves, e.g. {missing[:3]}")
    curves = {k: sorted(v) for k, v in curves.items()}            # by target coverage: full coverage last
    classical = [m for m in cfg["methods"] if m not in COV_NOT_CLASSICAL]
    strongest = {(c, lvl): max(classical, key=lambda m: curves[c, lvl, m][-1][2])
                 for c, _ in COV_CLASSIFIERS for lvl in COV_LEVELS}
    return {"methods": cfg["methods"], "fractions": cfg["levels"], "curves": curves, "strongest": strongest}


def accuracy_coverage_numbers(data: dict) -> dict:
    """The accuracy at full coverage of the curves drawn in colour, and the
    classical method each panel names."""
    def full(c: str, panel: str, m: str) -> float:
        return data["curves"][c, panel, m][-1][2]

    out = {}
    for c, _ in COV_CLASSIFIERS:
        out[c] = {"clean": full(c, "clean", "clean")}
        for lvl in COV_LEVELS:
            s = data["strongest"][c, lvl]
            out[c][lvl] = {"strongest_classical": s, "csfr": full(c, lvl, "csfr"), "lama": full(c, lvl, "lama"),
                           "classical": full(c, lvl, s)}
    return out


def draw_accuracy_coverage(data: dict, fig_dir: Path = FIG_DIR, name: str = "accuracy_coverage") -> Path:
    """One row per classifier and one column per level, the families pooled:
    the accuracy on the images a classifier answers when it answers only at or
    above a confidence threshold, against the share it answers (coverage). CSFR,
    LaMa and the strongest classical method of the panel, named in it, in colour
    with markers; the clean images dashed; every other method thin grey. When
    every panel has the same strongest classical method, the legend names it once."""
    names = {_method_name(s) for s in data["strongest"].values()}
    shared = names.pop() if len(names) == 1 else None
    highlight = (("csfr", "CSFR", 0), ("lama", "LaMa", 1),
                 (None, f"{shared} (strongest classical)" if shared else "Strongest classical method (named)", 2))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(COV_CLASSIFIERS), len(COV_LEVELS), figsize=(TEXT_WIDTH_IN, 3.9),
                                 sharex=True, sharey="row", layout="constrained")
        for i, (c, cname) in enumerate(COV_CLASSIFIERS):
            for j, lvl in enumerate(COV_LEVELS):
                ax, s = axes[i, j], data["strongest"][c, lvl]

                def line(m: str, panel: str = lvl, **kw) -> None:
                    pts = data["curves"][c, panel, m]
                    ax.plot([p[1] for p in pts], [p[2] for p in pts], **kw)

                for m in data["methods"]:
                    if m not in ("csfr", "lama", s):
                        line(m, color=COV_OTHER, lw=0.5, zorder=1)
                line("clean", panel="clean", color="#0b0b0b", ls="--", lw=0.9, zorder=2)
                for m, _, k in highlight:
                    line(m or s, color=SERIES[k], marker=MARKERS[k], ms=3, markevery=4, lw=1.0, zorder=3 + k)
                if not shared:
                    ax.text(0.03, 0.04, f"strongest classical: {_method_name(s)}", transform=ax.transAxes,
                            color=INK_MUTED, fontsize=6.5)
                ax.set_xlim(0, 1)
                ax.grid(True, color="#e4e3df", lw=0.4)
                ax.set_axisbelow(True)
                ax.spines[["top", "right"]].set_visible(False)
                if i == 0:
                    ax.set_title(f"{lvl} ({data['fractions'][lvl]:.0%} missing)")
                if i == len(COV_CLASSIFIERS) - 1:
                    ax.set_xlabel("coverage")
                if j == 0:
                    ax.set_ylabel(f"{cname}\nselective accuracy")
        handles = [plt.Line2D([], [], color=SERIES[k], marker=MARKERS[k], ms=3, lw=1.0) for *_, k in highlight]
        handles += [plt.Line2D([], [], color="#0b0b0b", ls="--", lw=0.9), plt.Line2D([], [], color=COV_OTHER, lw=0.5)]
        labels = [label for _, label, _ in highlight] + ["Clean images", "Other methods"]
        fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False)
        return _save(fig, name, fig_dir)


def accuracy_coverage(fig_dir: Path = FIG_DIR, data_dir: Path = DATA_DIR, **kw) -> Path | None:
    data = accuracy_coverage_data(**kw)
    if data is None:
        return None
    _write_json(data_dir / "accuracy_coverage.json", accuracy_coverage_numbers(data))
    return draw_accuracy_coverage(data, fig_dir)


FIGURES = {"method_overview": method_overview, "accuracy_by_level": accuracy_by_level,
           "record_walkthrough": record_walkthrough, "record_comparison": record_comparison,
           "solver_convergence": solver_convergence, "jpeg_examples": jpeg_examples,
           "accuracy_coverage": accuracy_coverage}


def main(argv: list[str] | None = None) -> int:
    names = argv if argv else list(FIGURES)
    for n in names:
        out = FIGURES[n]()
        print(f"[figures_v2] {n}: {'pending' if out is None else out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
