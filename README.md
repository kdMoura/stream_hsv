# Offline Handwritten Signature Verification Using a Stream-Based Approach

This repository provides tools for generating dissimilarity data, training and testing writer-independent classifiers in batch mode, and converting batch data into a stream of handwritten signatures. Additionally, it implements a prequential evaluation (test-then-train) approach to assess the performance of classifiers on the stream, with either fully or partially labeled data. For partially labeled data, active learning query strategies select the signatures to be labeled within a labeling budget.

This repository contains the implementation of the following papers:

1. **Offline Handwritten Signature Verification Using a Stream-Based Approach** (ICPR 2024). [[paper](https://doi.org/10.1007/978-3-031-78119-3_19)] [[preprint](https://arxiv.org/abs/2411.06510)]
2. **Offline handwritten signature verification under a stream context with partially labeled data** (Pattern Recognition Letters, 2026), an extended version of the first paper. [[paper](https://doi.org/10.1016/j.patrec.2026.05.018)]

The tag `v1.0.0` contains the original code of the first paper. Active learning is available in later versions.

## Installation

This package requires Python 3.12 or later. Installation can be done with pip:

```bash
pip install git+https://github.com/kdMoura/stream_hsv.git
```

You can also clone this repository and install it with `pip install -e <path/to/repository>`.

## Usage

### Data generation
The `data.py` script is designed to generate dissimilarity data for both training and testing. 
Before applying the generation process, the datasets should:
1. Undergo preprocessing as outlined in https://github.com/tallesbrito/contrastive_sigver.
2. Have features extracted using the SigNet-S available in the same repository.
3. The resulting data should be a single .NPZ file containing:
   - `features`: shape (samples, features)
   - `y`: writer ID
   - `yforg`: 1 for forgery, 0 otherwise
     
To generate dissimilarity training datasets, use the `training_generation` subcommand: 
 
```bash
python -m shsv.data training_generation --n-data 5  \
--input-data <data.npz> --f-output-path /path/to/output/folder  \
--n-gen 12 --include-users 300 350
```

To generate dissimilarity test datasets, use the `test_generation` subcommand: 
```bash
python -m shsv.data test_generation --n-data 5  \
--input-data <data.npz> --f-output-path /path/to/output/folder \
--n-ref 12 --n-query 10 --include-users 0 300
```

### Model Learning and Testing

The `model.py` script is used for batch mode training and testing and also for the stream prequential (test-then-train) process. 

1. **Batch mode training:**
```bash
python -m shsv.model batch_train --model sgd \
--f-train-path /path/to/train/datasets/folder --f-output-path /path/to/output/folder
```

2. **Batch mode test:**
```bash
python -m shsv.model batch_test --f-model-path /path/to/models/folder \
--f-test-path /path/to/test/data/folder  \
--f-output-path /path/to/output/folder
```

3. **Stream prequential (fully labeled data):**
```bash
python -m shsv.model prequential --f-model-path /path/to/models/folder \
--f-test-path /path/to/test/data/folder \
--f-output-path /path/to/output/folder \
--n-ref 12 --chunk-size 600 --file-number 0
```

4. **Stream prequential with active learning (partially labeled data):**

Use `--labeling-budget` to set the proportion of signatures to be labeled in each chunk (e.g., 0.01 for 1%) and `--query-strategy` to choose how they are selected:

```bash
python -m shsv.model prequential --f-model-path /path/to/models/folder \
--f-test-path /path/to/test/data/folder \
--f-output-path /path/to/output/folder \
--n-ref 12 --chunk-size 600 --file-number 0 \
--labeling-budget 0.01 \
--query-strategy shsv.util.KdnSamplingN \
--query-strategy-params data_path=/path/to/train/datasets/folder/<training_file.npz> k=7
```

| `--query-strategy` | Description | `--query-strategy-params` |
|---|---|---|
| `shsv.util.RandomShsvN` (default) | Random sampling | - |
| `shsv.util.DistanceBasedSamplingN` | Hyperplane distance: signatures closest to the decision boundary | - |
| `shsv.util.KdnSamplingN` | k-Disagreeing Neighbors (kDN): signatures with the highest kDN score | `data_path`: training file of the initial model (required); `k`: number of neighbors (default 7) |
| `shsv.util.Dummy` | The model is never updated (static baseline) | - |

For kDN, `data_path` should be the same training file used to train the initial model, i.e., the one with the same file number (`_tr__n<file-number>_`).

The labeling budget is applied to the genuine and random forgery signatures of each chunk, as skilled forgeries are never used to update the model. When a signature is selected, all its dissimilarity samples (one for each reference signature) are labeled. SVM models are never updated.

To use a new strategy, create a class with a `query` method as described in `shsv/util.py` and pass its full import path to `--query-strategy`.

### Evaluation

The `evaluation.py` script contains functions to compute metrics on batch and stream predictions files.

1. **Batch evaluation:**
```bash
python -m shsv.evaluation batch --f-input-path /path/to/predictions/folder --f-output-path /path/to/output/folder \
--n-ref 1 2 3 5 10 12 --forgery skilled --thr-type global --fusions max mean min median
```

2. **Stream evaluation:**
```bash
python -m shsv.evaluation stream --f-input-path /path/to/predictions/folder --f-output-path /path/to/output/folder \
--forgery skilled --thr-type global --fusions max \
--window-size 400 --window-step 400
```
## Reproducibility Scripts

This repository includes three key scripts designed for the reproducibility of the experiments of the first paper (ICPR 2024):

1. **`reproduce_data.py`**: This script includes all necessary configurations to generate the datasets used in the experiments.

2. **`reproduce_model.py`**: This script includes all configurations for training the models and performing tests on the datasets.

3. **`reproduce_evaluation.py`**: This script performs the evaluation of the model results, including all necessary configurations to replicate the evaluation metrics presented in the study.

### Experiments with partially labeled data

The experiments of the second paper use the same data and initial SGD models generated by the scripts above, with 12 genuine signatures per user and 5, 10, 50 and 581 users (`u5_g12`, `u10_g12`, `u50_g12` and `u581_g12`). The prequential step is executed for each file number (0 to 4), each query strategy in the table above, and labeling budgets of 0.01, 0.05 and 0.1, with the following settings:

| Stream | `--f-test-path` | `--n-ref` | `--chunk-size` | `--stream-order` | Evaluation `--window-size` and `--window-step` |
|---|---|---|---|---|---|
| GPDS-S | `sgpds` | 12 | 600 | sequential | 400 |
| CEDAR+MCYT | `cedar` `mcyt` | 10 | 200 | random | 200 |

The static SGD baseline is obtained with `--query-strategy shsv.util.Dummy`, and the fully labeled results with `--labeling-budget 1.0`. Use a different output folder for each configuration.

**Note on kDN:** many signatures have the same kDN score, and the order in which NumPy sorts equal values depends on the CPU (e.g., on AVX-512 support). Therefore, kDN results may differ slightly between machines.

### Important Note:

While these scripts are fully configured and can be run as-is, it is **not advisable** to execute them sequentially due to the significant amount of time this would take. To optimize your workflow, it is recommended to adapt the execution by parallelizing the processes.

## Citation

If you use our code, please consider citing:

de Moura, K.G., Cruz, R.M.O., Sabourin, R. (2025). "Offline Handwritten Signature Verification Using a Stream-Based Approach". In: Antonacopoulos, A., Chaudhuri, S., Chellappa, R., Liu, CL., Bhattacharya, S., Pal, U. (eds) Pattern Recognition. ICPR 2024. Lecture Notes in Computer Science, vol 15331. Springer, Cham. https://doi.org/10.1007/978-3-031-78119-3_19 ([preprint](https://arxiv.org/abs/2411.06510))

de Moura, K.G., Cruz, R.M.O., Sabourin, R. (2026). "Offline handwritten signature verification under a stream context with partially labeled data". Pattern Recognition Letters. https://doi.org/10.1016/j.patrec.2026.05.018
