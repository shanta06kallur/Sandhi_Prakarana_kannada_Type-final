# Sandhi_Prakarana (Kannada)

Neural models for Kannada Sandhi on a corpus of 10,084 annotated word pairs:

| Task | Input → output |
|---|---|
| Sandhi formation | prefix + suffix → joined word |
| Sandhi splitting (Sandhi-Vicceda) | joined word → prefix + suffix |
| Sandhi type identification | joined word → one of 10 Sandhi types |
| Joint split + type | joined word → prefix + suffix + type |

Five models are compared: RNN, LSTM and BiLSTM encoder–decoders (Keras), IndicBART and mT5-small (PyTorch / Transformers). Every model is trained with five random seeds (42, 1, 2, 3, 4) and compared with significance tests.

## Results

Test-set scores in %, mean ± standard deviation over five seeds (2,022 held-out words).

| Model | Formation (word acc.) | Splitting (word acc.) | Type (accuracy) |
|---|---|---|---|
| RNN | 20.55 ± 12.46 | 55.69 ± 2.46 (two-stage) | 89.87 |
| LSTM | 32.54 ± 4.13 | 59.69 ± 1.40 (two-stage) | 91.09 |
| BiLSTM | 74.09 ± 0.63 | **81.95 ± 1.57** (two-stage) | 94.19 ± 0.61 |
| IndicBART | **93.81 ± 0.29** | 80.60 ± 0.33 | 94.24 ± 0.41 |
| mT5-small | 88.18 ± 1.17 | 81.15 ± 1.28 | **95.71 ± 0.45** |

- Formation: IndicBART is significantly better than every other model (p < 0.001).
- Splitting: the two-stage BiLSTM (196 K parameters), IndicBART and mT5 are not significantly different (p = 0.128 and p = 0.403). End-to-end recurrent splitting is much weaker (BiLSTM 45.07 ± 3.16).
- Type: mT5 is significantly better than IndicBART (p < 0.001); BiLSTM and IndicBART are tied (p = 0.885).

All numbers are in `Sandhi_Type/results/paper_numbers.json`; all tests are in `Sandhi_Type/results/paper_significance.csv`.

## Repository layout

| Path | Contents |
|---|---|
| `Data/sandhiset.txt` | Corpus, one pair per line: `word => prefix + suffix -> Sandhi type` |
| `Sandhi_Type/` | **Main code**: all experiments reported in the manuscript |
| `Sandhi_Type/results/seeds/` | Per-seed predictions and scores of all 65 runs |
| `Sandhi/` | Earlier single-run formation notebooks (RNN, LSTM, BiLSTM, IndicBART) |
| `Sandhi_Vicceda/` | Earlier single-run splitting notebooks (RNN, LSTM, BiLSTM, IndicBART) |

The reported numbers come only from `Sandhi_Type/`. The notebooks in `Sandhi/` and `Sandhi_Vicceda/` are kept for reference: they use different test sets and include the Sandhi type in the model input, so their scores are not comparable.

## Setup

Python 3.12 with:

```bash
pip install -r requirements.txt
```

Tested with TensorFlow 2.21, PyTorch 2.15 and Transformers 5.22 on one GPU.

## Reproducing the experiments

Run everything from `Sandhi_Type/`. The train / test split is fixed by a hash of the word (8,062 train / 2,022 test), so every model sees the same held-out words; the seed changes only initialisation, dropout and batch order. Run the jobs one at a time on a shared GPU.

```bash
cd Sandhi_Type

# Split + type (end-to-end): RNN | LSTM | BiLSTM | IndicBART | mT5
python run_seed.py --model BiLSTM --seed 42

# Formation: RNN | LSTM | BiLSTM | IndicBART | mT5
python run_task_seed.py --task formation --model IndicBART --seed 42

# Two-stage window splitting: RNN | LSTM | BiLSTM
python run_task_seed.py --task windowsplit --model BiLSTM --seed 42
```

Each run writes `<name>_seed<k>_predictions.csv` and `<name>_seed<k>_scores.json` to `results/seeds/`. Finished runs are skipped unless `--force` is given.

Single-run notebooks with training curves and confusion matrices: `Sandhi_split_type_{rnn,lstm,bilstm}.ipynb`, `IndicBART_split_type.ipynb`, `mT5_split_type.ipynb`. `Multi_seed_significance.ipynb` aggregates the seeds and runs the significance tests.

## Rebuilding tables and figures

```bash
cd Sandhi_Type && PAPER_DIR=paper_output python make_paper_results.py
```

This recomputes every table and figure from `results/seeds/` into `paper_output/` (at the repository root) and writes `results/paper_numbers.json` and `results/paper_significance.csv`. The manuscript sources are not part of this repository.

## License

[GPL3](https://www.gnu.org/licenses/gpl-3.0.en.html)
