# CSFR: constraint-driven sparse fragment reconstruction

Code, data and result files for the paper *Constraint-Driven Sparse
Reconstruction of Forensic Image Fragments with a Validated Sensitivity Record*.

CSFR fills the lost pixels of a decoded image fragment with the unique minimiser
of a strictly convex objective (smoothed DCT sparsity, total variation and a
high-frequency penalty), with the observed pixels and the 8-bit range as hard
constraints. Each output carries a Frank-Wolfe gap that certifies it and, on
request, a sensitivity record: the derivative of the output with respect to the
observed pixels. The paper measures what these cost in accuracy against eleven
other methods, one of them learned (LaMa).

## Check the released results

```bash
pip install -r requirements.txt
bash scripts/verify.sh
```

`verify.sh` runs the test suite, regenerates every number in the running text
(`paper/numbers_v2.tex`) and every table of the paper and the supplement from
the files in `results/`, and builds both documents and the IEEE Access version
of the same source. It exits non-zero on a failing test, an undefined
reference, a table that no longer matches its source file, or a result still
marked pending. It needs `pdflatex` and `bibtex` on `PATH` (or `PDFLATEX`,
`BIBTEX` and `MIKTEX_BIN` set) and takes 15 to 20 minutes on the 8-core
workstation of the paper, most of it the test suite. The first run downloads
SVHN (about 246 MB) for the downstream smoke test.

Nothing in the paper is typed by hand from a result file:

| what | generator | source |
|---|---|---|
| numbers in the text | `scripts/render_numbers_v2.py` | the CSV and JSON files in `results/` |
| tables | `scripts/render_tables_v2.py` | the same files, spliced between `% BEGIN AUTO` and `% END AUTO` |
| figures | `scripts/render_figures_v2.py` | the same files; the plotted values go to `results/figures_v2/*.json` |

A number macro refuses to render when a sentence that types a word around it
("every", "none", "significant") stops holding for the values, and
`tests/test_numbers_v2.py` keeps those sentences in the manuscript.

## Layout

| path | content |
|---|---|
| `src/` | the objective and solver, the sensitivity record, the comparison methods, masks and metrics |
| `scripts/` | one script per experiment, the statistics, the generators of numbers, tables and figures, and the venue builds |
| `configs/` | the configurations the experiments ran with |
| `data/` | the patch corpora with source-image labels and extraction manifests ([data/README.md](data/README.md)) |
| `results/` | the files behind every table, figure and number, with the certificate of every sweep solve |
| `paper/` | manuscript, supplement, bibliography and figures |
| `tests/` | tests of the method and the analyses, and checks of the paper against its sources |

`results/` holds the per-patch metrics and certificates of the three sweeps, the
statistics, and the summary files of every other experiment. It does not hold
the reconstructed arrays, the per-image predictions of the downstream tasks or
the per-case files of the JPEG, mask-error and full-resolution experiments; the
campaign regenerates them. The exceptions are the arrays the record and JPEG
figures are drawn from, listed in `.gitignore`.

## Re-running the experiments

```bash
python -I scripts/fetch_corpora.py jpeg-corruption-set   # JPEG sources, checked against their SHA-256
python -I scripts/fetch_corpora.py kodak
bash scripts/setup_lama_venv.sh                           # LaMa, in its own environment
bash scripts/setup_ocr_venv.sh                            # EasyOCR, in its own environment
bash scripts/run_round2_campaign.sh sweeps      # the three patch sweeps and the ablation
bash scripts/run_round2_campaign.sh lama        # LaMa on the sweep cells
bash scripts/run_round2_campaign.sh analysis    # statistics, record fidelity, oracle, Bounded-Unknown, solver comparison
bash scripts/run_round2_campaign.sh forensic    # mask errors and byte-corrupted JPEG files
bash scripts/run_round2_campaign.sh downstream  # SVHN with two classifiers, and OCR
bash scripts/run_round2_campaign.sh idle        # cost benchmark and full-resolution images, on an idle machine
```

Every step resumes where it stopped. `bash scripts/run_campaign_detached.sh
<stages>` runs stages detached from the terminal, and `python
scripts/campaign_processes.py status|pause|resume|stop` controls them. The
sweeps and the downstream stage take the longest.

## Environment, seeds and determinism

- The main environment is Windows 11 on 8 physical cores without a GPU, with
  Python 3.14.6, PyTorch 2.13.0 (CPU) and OpenCV 5.0.0, pinned in
  `requirements.txt`. LaMa and EasyOCR run in separate environments built by the
  two setup scripts.
- Each sweep writes its interpreter, platform, package versions and the SHA-256
  of the patch array it read to `run_metadata.json`; the benchmark and the
  downstream runs write `environment.json`.
- Two artefacts come from the first version of the study on Linux with an
  NVIDIA T4: the outputs of the fixed-budget Adam arm of the solver comparison
  (`results/csfr_sweep_2d_v2/`) and the CNN classifier
  (`results/downstream/classifier.pt`). Their environment records say so.
- Masks come from seeds 0, 1 and 2 in every sweep. The contiguous and truncation
  families draw nothing at random, so their seeds share one mask.
- CSFR has no stochastic step. The classical methods run in single-thread worker
  processes, so their outputs do not depend on the parallelism. The
  OpenCV-contrib shift-map implementation is the exception: its output depends
  on what its process computed before, so it runs in a fresh interpreter for
  every call, and the paper reports its run-to-run variation.
- Bit-for-bit agreement across hardware and library versions is not claimed.
  What carries across machines is the certificate: a re-run reaches the same
  minimiser to the tolerance the paper calibrates.
- The `git_commit` field of a `run_metadata.json` names a commit of the
  development history, which was condensed into the history of this repository
  before release.

## Licence

MIT, see [LICENSE](LICENSE).
