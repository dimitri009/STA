# Towards Automated P&ID Digitization: Graph-BasedOCR Consolidation and Global Symbol–Tag Association
Graph-Based OCR Consolidation and Global Symbol–Tag Association


![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)

Implementation of the paper:

**Towards Automated P&ID Digitization: Graph-Based OCR
 Consolidation and Global Symbol–Tag Association**

This repository provides an end-to-end framework for extracting engineering symbols and instrument tags from scanned P&ID diagrams and automatically associating them.

The pipeline combines:

- Tiled OCR using PP-OCRv5
- OCR consolidation through duplicate removal and graph-based text merging
- Symbol detection using RF-DETR
- SAHI sliced inference for large engineering drawings
- Global symbol–tag association using the Hungarian algorithm

---

## Repository Structure

```text
.
├── pid_pipeline_.py
├── requirements.txt
├── install.sh
├── dataset.yaml
├── model/
│   └── checkpoint_best_total.pth
├── samples/
└── README.md
```

---

## Requirements

The code was developed and tested with:

- Python 3.10
- PyTorch 2.8
- PaddleOCR 3.4
- RF-DETR 1.4
- SAHI 0.11
- Paddlepadlle 3.2.0 (cpu)

---

## Installation

### Using the provided installation script

```bash
chmod +x install.sh
./install.sh
```

### Manual installation

```bash
python3.10 -m venv .venv

source .venv/bin/activate

pip install --upgrade pip

pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0

pip install -r requirements.txt
```

---
## Pre-trained Model Weights

The pre-trained **RF-DETR** model used in this project is available on Hugging Face:

👉 **https://huggingface.co/dimtri009/rfdetr-pid-detector**

### Download

Download the checkpoint:

```text
checkpoint_best_total.pth
```

### Installation

Create a `model` directory in the project root (if it does not already exist) and place the downloaded checkpoint inside.

---
## Running the Pipeline

Run the complete OCR, symbol detection, and association pipeline:

```bash
python pid_pipeline_.py \
    --image samples/100.jpg \
    --yaml dataset.yaml \
    --weights model/checkpoint_best_total.pth
```

### Arguments

| Argument | Description |
|-----------|-------------|
| `--image` | Input P&ID image |
| `--yaml` | Dataset YAML file containing class mappings |
| `--weights` | RF-DETR checkpoint |
| `--no-viz` | Disable generation of visualization images |

---

## Pipeline Overview

### 1. Tiled OCR

Large P&ID drawings are divided into overlapping tiles:

- Tile size: 1280 × 1280 pixels
- Overlap: 640 pixels

PP-OCRv5 is applied independently to each tile.

This strategy significantly reduces missed text detections compared with processing the entire drawing at once.

---

### 2. OCR Consolidation

#### Duplicate Removal

Overlapping tiles often produce duplicate OCR detections.

Detections are clustered using:

- Intersection-over-Union (IoU)
- Bounding-box containment

The highest-quality detection is retained.

#### Graph-Based Text Merging

Engineering tags frequently span multiple OCR boxes.

Example:

```text
FIT
101
```

is reconstructed as:

```text
FIT 101
```

A new bounding box enclosing the complete tag is then created.

---

### 3. Symbol Detection

Engineering symbols are detected using a fine-tuned RF-DETR model.

To improve performance on large drawings, SAHI sliced inference is applied using:

- Slice size: 1280 × 1280 pixels
- Overlap: 20%

Using the same resolution during training and inference substantially reduces missed symbol detections.

---

### 4. Symbol–Tag Association

Detected symbols and text candidates are associated using a minimum-cost bipartite matching formulation.

The cost function combines:

- Geometric proximity
- Horizontal alignment
- Spatial containment
- Tag-pattern validation
- Text completeness priors

The globally optimal assignment is then computed using the Hungarian algorithm.

---

## Outputs

For each processed image, a folder is created:

```text
results/<image_name>/
```

containing:

| File | Description |
|--------|--------|
| `01_raw_ocr.png` | Raw OCR detections |
| `02_cleaned_ocr.png` | OCR after consolidation |
| `03_symbols.png` | Symbol detection results |
| `04_associations.png` | Final symbol–tag associations |
| `associations.xlsx` | Structured results in Excel format |
| `associations.json` | Structured results in JSON format |

---

## Reproducing the Experiments

### OCR Slicing

To evaluate the tiled OCR strategy:

1. Run OCR on the complete image.
2. Run OCR using the tiled strategy.
3. Compare the number of missed tags.

The tiled approach significantly improves text completeness on large engineering drawings.

---

### RF-DETR Symbol Detection

The RF-DETR detector was fine-tuned on the Dataset-P&ID benchmark for 10 epochs.

Final test-set performance:

| Metric | Value |
|----------|----------|
| mAP@50:95 | 97.99% |
| mAP@50 | 99.97% |
| Precision | 99.97% |
| Recall | 99.00% |


---

### Symbol–Tag Association

The final association stage links each detected symbol to its most likely instrument tag.

Results can be inspected in:

```text
04_associations.png
associations.xlsx
associations.json
```

Each association contains:

- Symbol class
- Symbol confidence
- OCR text
- OCR confidence
- Bounding boxes
- Association cost

---

## Acknowledgements

This work builds upon several excellent open-source projects:

- **RF-DETR** – Object detection framework used for engineering symbol detection.  
  GitHub: https://github.com/roboflow/rf-detr

- **SAHI** – Slicing Aided Hyper Inference used for high-resolution tiled object detection.  
  GitHub: https://github.com/obss/sahi

- **PP-OCRv5 (PaddleOCR)** – OCR framework used for text detection and recognition in P&ID diagrams.  
  Project page: https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5.html  
  Paper: https://arxiv.org/abs/2603.24373

We gratefully acknowledge the authors and contributors of these projects for making their work publicly available.

---

## Citation

If you use this repository or the pre-trained model in your research, please cite our paper:

```bibtex
@inproceedings{10.1145/3820755.3832800,
author = {Dimitri Romaric, Nguinwa Mbakop and Marinai, Simone},
title = {Towards Automated P&ID Digitization: Graph-Based OCR Consolidation and Global Symbol-Tag Association},
year = {2026},
isbn = {9798400727863},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3820755.3832800},
doi = {10.1145/3820755.3832800},
abstract = {Piping and Instrumentation Diagrams (P&IDs) are essential engineering documents, but many remain available only as scanned PDFs, limiting their integration into digital workflows. Automatic extraction of structured information from these drawings is challenging due to large document sizes, small text annotations, and ambiguous symbol-tag relationships.This paper presents an end-to-end framework for automatic instrument-tag extraction and association from scanned P&IDs. A tiled OCR strategy with graph-based text merging improves text completeness and reconstructs fragmented engineering tags. For symbol detection, an RF-DETR model fine-tuned on the Dataset-P&ID benchmark achieves 99.96\% mAP@50 and 99.97\% precision, while SAHI-based inference slicing improves performance on large drawings.To automate symbol-tag association, we formulate the problem as a minimum-cost bipartite matching task that combines geometric, semantic, and spatial cues and solves it globally using the Hungarian algorithm. Results on Dataset-P&ID demonstrate accurate tag reconstruction, highly reliable symbol-tag associations, and a substantial reduction in manual annotation effort, providing an effective foundation for large-scale P&ID digitization. The code is available at https://github.com/dimitri009/STA.},
booktitle = {Proceedings of the 2026 ACM Symposium on Document Engineering},
articleno = {26},
numpages = {4},
keywords = {Document Digitization, OCR, Engineering Drawing Analysis, Symbol Detection, Information Extraction, Hungarian Algorithm},
location = {Fribourg, Switzerland},
series = {DocEng '26}
}
```
