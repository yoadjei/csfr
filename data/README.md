# Data

## Patch corpora (committed)

| file | content | source images |
|---|---|---|
| `patches_govdocs1_v2.npy` | 600 grey 64x64 patches, uint8, at most two per image; the primary corpus | 496 (GovDocs1 archives 000-009) |
| `patches.npy` | 300 grey 64x64 patches, uint8 | 6 (DFRWS 2006 challenge image) |
| `patches_kodak.npy` | 240 grey 64x64 patches, uint8, at most ten per image | 24 (Kodak lossless true colour suite) |

Each corpus comes with a `*_cluster.npy` (the source image of each patch, the
unit the bootstrap resamples) and a `*_manifest.json` (the extraction protocol,
the patch count per image, the patch coordinates and the SHA-256 of every source
byte range). `scripts/extract_patches.py` rebuilds them. Each sweep records the
SHA-256 of the corpus it read in `results/sweep_v2_*/run_metadata.json`, and
`tests/test_manuscript_consistency.py` checks the committed arrays against it.

DFRWS 2006 is concentrated: two images supply 77% of its patches, so its results
carry intervals over source images and are secondary to those of GovDocs1.

## Full-resolution images (committed)

`full_mikus_11-carve-fat/` and `full_mikus_12-carve-ext2/` hold the three colour
JPEGs carved from each of the Nick Mikus DFTT images #11 (FAT32) and #12 (ext2),
decoded to PNG. `scripts/run_fullres.py` uses them with the Kodak images and the
first files of the JPEG set.

## Byte-corrupted JPEG set

`python -I scripts/fetch_corpora.py jpeg-corruption-set` downloads the GovDocs1
JPEGs and carves the Mikus JPEGs into `jpeg_corruption/src/`, checked against
the SHA-256 in `jpeg_corruption/manifest.json`. Only `govdocs_002.jpg`, the file
of the paper's JPEG figure, is committed; the figure is rebuilt from it.

## OCR lines

`ocr/manifest.json` lists the text lines of the OCR task: the source file, the
box of each line, the selection rule and the EasyOCR environment that chose
them. `scripts/run_ocr_task.py` cuts the lines from the JPEG set.

## Fetched on first use, not committed

- Kodak: `python -I scripts/fetch_corpora.py kodak` writes the 24 images to
  `kodak/`; they were released by Eastman Kodak for unrestricted use.
- GovDocs1 archives: `python -I scripts/fetch_corpora.py govdocs1`.
- SVHN: `src/downstream.py` downloads the test and training sets to `svhn/`
  (about 246 MB) the first time the downstream task runs. MNIST is a fallback
  the paper does not use.

## Frozen classifiers (in results/)

`results/downstream/classifier.pt` (the CNN of the first version of the study)
and `results/downstream_v2/classifier_resnet.pt` (the residual network,
`scripts/train_resnet_classifier.py`) are committed. The downstream task reads
them frozen; retraining either on another device or torch build would move its
clean accuracy and every number measured against it.
