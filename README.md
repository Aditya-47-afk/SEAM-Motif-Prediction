# SEAM Motif Prediction on USAir97

A Python/Colab implementation of the SEAM-style higher-order motif prediction pipeline on the static USAir97 airline network.

## Motifs

The current notebook implements **3-clique prediction**.

The candidate motif is represented by three vertices. Positive samples are sampled from triangles in USAir97, while negative samples are hard open triangles containing exactly two of the three possible edges.

## Pipeline

```text
USAir97 graph
     |
     v
Graph preprocessing / edge masking
     |
     v
Node2Vec-style random-walk embeddings
     |
     v
Motif sampling
     |
     v
1-hop enclosing subgraph
     |
     v
Inner + outer structural labels
     |
     v
3-layer GCN
     |
     v
k-SortPooling / SortAggregation
     |
     v
Fully connected classifier
     |
     v
ROC-AUC
```

## Dataset

USAir97 contains 332 vertices and 2,126 edges representing US cities and airline connections.

The notebook downloads the dataset automatically from Network Repository during execution.

Dataset:
https://networkrepository.com/USAir97.php

## Configuration

The main experimental parameters in the notebook are:

- `NUM_SAMPLES = 1000`
- `HOP = 1`
- `EMB_DIM = 64`
- `EPOCHS = 100`
- `LR = 0.002`
- `K_SORT = 30`

Change `NUM_SAMPLES` to run experiments with a different sample count.

## Files

- `SEAM_USAir97.ipynb` — original Google Colab notebook
- `seam_usair97.py` — Python version of the notebook code
- `requirements.txt` — Python dependencies
- `.gitignore` — files excluded from Git

## Running in Google Colab

Upload `SEAM_USAir97.ipynb` to Google Colab and run the cell.

The notebook installs its dependencies and downloads USAir97 automatically.

## Evaluation

The implementation reports ROC-AUC using the validation predictions.

## Note

This repository contains the current experimental implementation used in the project. It is intentionally kept close to the notebook implementation rather than being presented as the authors' official SEAM source code.
