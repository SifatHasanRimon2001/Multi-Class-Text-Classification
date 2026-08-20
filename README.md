# Multi-Class Text Classification — Word Representations × ML/NN Benchmark

A controlled benchmark measuring how **four word representation techniques** interact with **ten
classification models** on the Yahoo! Answers Topic Classification corpus (10 classes), closing
with an evidence-backed comparison of the strongest classical Machine Learning pairing against
the strongest Neural Network pairing.

The deliverable is **[`project.ipynb`](project.ipynb)** — one self-contained notebook, committed
with every output rendered. Open it and read; nothing needs to be run to see the results.

---

## The experiment matrix

| Representation | Type | Fitted on | Models | Runs |
|---|---|---|---|---|
| Bag of Words | sparse count | training fold | Random Forest, Logistic Regression, Naive Bayes, DNN | 4 |
| TF-IDF | sparse weighted | training fold | Random Forest, Logistic Regression, Naive Bayes, DNN | 4 |
| GloVe 300d | dense pretrained | pretrained, aligned to corpus vocabulary | DNN, SimpleRNN, GRU, LSTM, BiSimpleRNN, BiGRU, BiLSTM | 7 |
| Skip-gram 300d | dense learned | training fold (Word2Vec `sg=1`) | DNN, SimpleRNN, GRU, LSTM, BiSimpleRNN, BiGRU, BiLSTM | 7 |
| | | | **Total** | **22** |

69 hyperparameter tuning trials ran on top of those 22, logged individually with rejected
configurations included.

---

## Results

From the committed run — `smoke` profile, seed 42, 18,000 training documents, 5,000 held-out
test documents. Full table in
[`outputs/results/master_comparison.csv`](outputs/results/master_comparison.csv).

| Rank | Pairing | Family | Accuracy | Macro-F1 | Train (s) | Inference (ms/1k) |
|---:|---|---|---:|---:|---:|---:|
| 1 | GloVe + BiLSTM | NN | 0.6776 | **0.6755** | 141 | 1339 |
| 2 | GloVe + BiGRU | NN | 0.6744 | 0.6708 | 122 | 1189 |
| 3 | TF-IDF + DNN | NN | 0.6758 | 0.6705 | 14 | 177 |
| 4 | BoW + DNN | NN | 0.6648 | 0.6635 | 14 | 155 |
| 5 | GloVe + DNN | NN | 0.6672 | 0.6608 | 8 | 55 |
| 6 | TF-IDF + Logistic Regression | ML | 0.6636 | 0.6605 | 8 | **0.92** |
| 8 | TF-IDF + Naive Bayes | ML | 0.6722 | 0.6580 | **0.02** | 0.83 |
| … | | | | | | |
| 21 | GloVe + SimpleRNN | NN | 0.5456 | 0.5082 | 40 | 489 |
| 22 | Skip-gram + SimpleRNN | NN | 0.4936 | 0.4498 | 34 | 486 |

**Head to head.** The best neural pairing beats the best classical one by **+0.0151 macro-F1** —
a real margin, not noise. It also costs roughly **17× more to train and 1,450× more to serve**,
and cannot explain an individual decision. §8.3 recommends the linear model for production and
the BiLSTM only if accuracy is the sole axis, and says why.

> Accuracy and F1 are deterministic under seed 42 and reproduce exactly. The **timing columns
> and the cost ratios derived from them are wall-clock** and drift a few percent between runs
> and a lot between machines — read them as orders of magnitude, not measurements.

**Four findings worth the read:**

- **The EDA predicted the errors.** §2.8 ranked all 45 class pairs by vocabulary overlap before
  any model existed. §8.5 checks that ranking against the champion's confusion matrix:
  **Spearman ρ = 0.839, p = 5.9e-13**. The residual error is a property of the label set, not a
  modelling failure.
- **SimpleRNN is last in both representations**, 0.226 macro-F1 behind the leader — a clean
  demonstration of vanishing gradients over 100 timesteps.
- **Naive Bayes reaches 0.658 macro-F1 in 23 milliseconds**, within 0.018 of the champion that
  takes 141 seconds. The cost axis is where this benchmark gets interesting.
- **Lemmatisation beat stemming**, and the notebook overrode its own configured default
  (`NORMALISER = "stem"`) to say so. §3.4 runs all three normalisers under an identical probe
  rather than asserting a preference.

> These are `smoke`-profile numbers — the complete matrix on a stratified sample. Real and
> internally consistent, but not a maximal-accuracy result. See **Compute profiles**.

---

## Quick start

```bash
git clone https://github.com/SifatHasanRimon2001/Multi-Class-Text-Classification.git
cd Multi-Class-Text-Classification
pip install -r requirements.txt
```

Python 3.10–3.13 all work. Verified on Python 3.13 with TensorFlow 2.21, Keras 3.15 and
gensim 4.4.

Place the data — neither is in version control, both are large and freely available:

```
dataset/train.csv          1,399,999 rows, columns: "QA Text", "Class"
dataset/test.csv              59,999 rows, same schema
glove/glove.6B.300d.txt    from https://nlp.stanford.edu/projects/glove/
```

Then:

```bash
jupyter notebook project.ipynb
```

### Compute profiles

`CFG.PROFILE` in §0.4 sets the budget. **The notebook ships set to `"smoke"`**, which runs the
complete 22-run matrix and every tuning campaign on a stratified sample — the cheapest way to
confirm the whole stack works before committing hours to it.

| Profile | Train docs/class | Test docs | Epoch cap | Wall clock |
|---|---:|---:|---:|---|
| `smoke` | 2,000 | 5,000 | 2 | ~1 h CPU — full matrix, small sample |
| `standard` | 20,000 | all 292,000 | 8 | ~1 h GPU · **12 h+ on CPU** |
| `full` | all ~117,000 | all 292,000 | 8 | GPU only, many hours |

The twelve gated and bidirectional recurrent models dominate the CPU figure. Budget ~1.9 GB of
disk for `outputs/` — §6 serialises all 22 trained models so §7 can score them without
retraining.

### The 80/20 split

The specification states the corpus ships 80/20; the delivered files are 1,399,999 / 59,999, a
**96/4** split. §1.2 corrects this by **moving** (never copying) a stratified, seeded sample of
232,001 documents from training into test:

```
train : 1,399,999  ->  1,167,998      Final split : 80.00% / 20.00%
test  :    59,999  ->    292,000      Documents in both : 0
```

29,200 test documents per class, imbalance ratio 1.0000 on both sides, zero overlap. The cell
asserts every one of those properties — a re-partition done wrong is worse than none. Set
`CFG.TARGET_TEST_FRACTION = None` to use the files exactly as shipped.

One consequence worth knowing: 1.4M/60k is the canonical partition for this corpus, so these
absolute numbers are **not** comparable to published Yahoo! Answers results. The internal
comparison across the 22 runs is unaffected — all 22 see identical splits.

---

## Repository layout

```
project.ipynb                            the deliverable — executed, 223 cells, 108 figures
requirements.txt                         convenience installer (the notebook does not read it)
text-classification-benchmark-spec.md    the specification this implements
dataset/                                 train.csv, test.csv          (not committed)
glove/                                   glove.6B.300d.txt            (not committed)
outputs/
├── results/                             committed — the evidence, ~220 KB
│   ├── master_comparison.csv              all 22 runs, identical columns
│   ├── tuning_log__<hash>.csv             69 trials incl. rejected configurations
│   ├── decision_record.csv                every hyperparameter + the alternatives tried
│   ├── classification_reports.json        per-class report for all 22 runs
│   ├── experiment_runs__<hash>.json       full run records incl. confusion matrices
│   ├── per_class_f1.csv                   22 x 10 per-class F1 grid
│   ├── best_ml_vs_best_nn.csv             the six-dimension head-to-head
│   ├── eda_findings.csv                   all 18 registered findings
│   ├── representation_config.csv          the Phase 3 configuration record
│   ├── final_configurations.csv           what each of the 22 runs actually ran with
│   ├── test_custody_audit.csv             every access to the sealed test split
│   ├── run_manifest.json                  seed, config hash, versions, timings
│   └── requirements-lock.txt              exact pins from the interpreter that ran
├── figures/                             committed — 108 PNGs, one chart each
├── models/                              NOT committed — 1.8 GB, 22 serialised models
└── artifacts/                           NOT committed — 93 MB of hash-keyed caches
```

`models/` and `artifacts/` regenerate from the notebook; deleting them is safe.

Files carrying `__<hash>` are keyed by the configuration fingerprint. Changing a setting — or
even moving the project, since `DATA_DIR` is part of the config — produces a new hash and new
files. That is intentional: it stops a run from silently resuming under someone else's
settings. Old fingerprinted files are safe to delete once that run's evidence is no longer
needed.

**The notebook is self-contained.** It reads only `dataset/*.csv` and `glove/glove.6B.300d.txt`.
No companion module, no config file. Setup instructions, the dependency list and the GPU notes
all live inside it, in §0 under *"How to run this notebook"*.

---

## How the notebook is organised

| § | Phase | What happens |
|---|---|---|
| 0 | Setup | Environment probe, parallel-backend probe, NLTK capability checks, frozen config, seeding, shared utilities, test-set custody guard |
| 1 | Data | Loading, 80/20 re-partition, schema contract, label inventory, stratified sampling, train/validation split |
| 2 | **Phase 1 — EDA** | Data quality, class balance, length profiles, document template, vocabulary and OOV curves, discriminative terms, class-overlap prediction, findings summary |
| 3 | **Phase 2 — Preprocessing** | Finding→step audit, the shared pipeline, worked example, stemming vs lemmatisation decided by experiment, sequence-length confirmation |
| 4 | **Phase 3 — Representations** | BoW, TF-IDF, sequence encoding, GloVe alignment, Skip-gram, embedding sanity checks, leakage audit |
| 5 | **Phase 4 — Models & tuning** | Evaluation harness, model factories, budget calibration, manual tuning across five families with a full trial log |
| 6 | Experiment matrix | All 22 runs, resumable, with per-run training curves |
| 7 | Final evaluation | Test set unlocked once; master table, 22 confusion matrices, per-class heatmap, 22 classification reports |
| 8 | Analysis | Best/worst per family, best ML vs best NN across six dimensions, representation effect, error analysis, misclassified examples, interpretability, decision record, threats to validity, conclusions |
| 9 | Reproducibility | Artifact inventory, custody audit trail, run manifest, Definition of Done, lock file |

§9.4 verifies the specification's 12-point Definition of Done programmatically against the
artifacts on disk. The committed run reports **12/12**.

**One chart per figure.** No subplot grids: every graph gets its own axes, title and PNG, so each
reads at full size and drops straight into a report. Multi-part figures share a number with a
letter suffix (2.3a, 2.3b, 2.3c); per-item series are numbered (7.2.1–7.2.22, one confusion
matrix per run; 2.7.1–2.7.10 and 8.6.1–8.6.10, one per class; 6.1.1–6.1.15, one training curve
per neural run).

---

## Design decisions worth knowing about

**The test split is under lock.** A `TestSetVault` seals it on load and raises `LeakageError` on
any read before §7 unlocks it with an explicit reason. §1.2 deliberately trips the guard to
prove it works. Every access is timestamped into an audit trail printed in §9.2 and committed to
`test_custody_audit.csv`. The single Phase-1 read needed to measure train→test OOV goes through
a separate `diagnostic()` door that stamps it non-decisional. Committed run: **1 diagnostic read,
1 privileged read after unlocking, vault re-sealed at the end**.

**Vectorisers are fitted on the training *fold*, not the training *sample*.** Stricter than
fitting on all of `train.csv`: if the vectoriser has already seen validation documents,
validation stops being an honest proxy for test and every tuning decision inherits the optimism.

**Resources are verified by use, not by file path.** `nltk.data.find("corpora/wordnet")` raises
`LookupError` on installations where the lemmatiser works perfectly — modern NLTK ships WordNet
as a zip with no extracted directory. Trusting that probe silently disabled §3.4's lemmatisation
arm, which is the comparison the spec explicitly asks for. §0.3 now tests the capability.

**GloVe is aligned to the pipeline's output vocabulary.** GloVe ships surface forms; the pipeline
emits normalised tokens. §4.4 resolves any entry that misses a direct lookup to the centroid of
its surface forms' vectors, and reports the recovery either way — including when it turns out to
be small, which is itself a finding about the normaliser.

**Preprocessing traces to evidence.** EDA findings are registered programmatically as they are
computed; §3.1's audit table renders from that registry, so a step cannot be justified by a
finding that was never measured. Steps considered and *rejected* are listed too.

**Tuning is manual, one axis at a time, and fully logged** — including rejected configurations,
with wall-clock cost and verdict for each. §8.8 generates the decision record from that log, and
every tuning block is guarded so re-running the notebook cannot duplicate trials.

**The matrix is resumable.** Every completed run is flushed to disk immediately, so a kernel
restart costs the run in flight rather than the matrix.

---

## Troubleshooting

**`ModuleNotFoundError: _posixsubprocess` during a scikit-learn fit** — joblib older than 1.5.2
on Python 3.13/Windows. §0.1 probes for this and falls back to single-core; the fix is
`pip install -U "joblib>=1.5.2"`. Check for an old copy shadowing your environment:

```bash
python -c "import joblib; print(joblib.__version__, joblib.__file__)"
```

**No GPU detected on Windows** — expected. TensorFlow dropped native Windows GPU support after
2.10 and warns about it on import. Use WSL2, pin `tensorflow==2.10` with Python 3.10, or run
Keras 3 on the PyTorch backend with `KERAS_BACKEND=torch`. Details at the bottom of
`requirements.txt`.

**Neural runs skipped** — TensorFlow/Keras missing; §0.1 reports it. §1–§4 and the classical runs
still execute, and §6.4 names every run that did not happen.

**Skip-gram runs skipped** — `gensim` missing. `pip install gensim`.

**Out of memory during the sparse DNN** — lower `CFG.BATCH_SIZE`. The 30,000-dimensional input is
streamed in densified mini-batches, so batch size is the only lever there.

**`protobuf` conflict with streamlit** — TensorFlow needs protobuf 7.x, streamlit pins `<7`. Give
this project its own virtualenv.

**Everything recomputed after I moved the folder** — expected. `DATA_DIR` is part of the config
fingerprint, so relocating the project invalidates the caches rather than silently reusing them.

**Starting clean** — delete `outputs/`. Caches, the results registry and the tuning log all live
there and all rebuild.

---

## Dataset

Yahoo! Answers Topic Classification — 10 balanced classes, each document a concatenation of
*Question Title*, *Question Content* and *Best Answer*. Shipped as 1,399,999 training and 59,999
test documents; §1.2 re-partitions to the specified 80/20 (1,167,998 / 292,000).

> Zhang, X., Zhao, J., & LeCun, Y. (2015). *Character-level Convolutional Networks for Text
> Classification.* NeurIPS 28.

Record your assigned access link in the `DATASET_SOURCE_URL` constant in §1.1 — it is written
into `outputs/results/run_manifest.json` so every results file carries its provenance.
