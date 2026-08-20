# Multi-Class Text Classification: A Comparison of Word Representations and ML/NN Models

**Project Specification & Delivery Guideline**

---

## 1. Objective

Build a reproducible benchmark that measures how four word representation techniques interact with ten classification models on a single multi-class corpus, and produce an evidence-backed comparison of the strongest classical machine learning pairing against the strongest neural pairing.

The deliverable is not a single model. It is a controlled comparison, a documented set of decisions, and a notebook another engineer can open and follow end to end.

## 2. Dataset

**Source:** `<dataset access link>` — record it here so the project is self-contained.

One dataset is assigned to the project and is the only dataset used throughout. Mixing corpora mid-project makes the comparison meaningless.

The corpus ships pre-split 80/20 as separate training and testing CSV files.

- The training set is used for model training and for the validation split that guides tuning.
- The testing set is reserved strictly for final evaluation. It is not used for model selection, early stopping, threshold tuning, or vocabulary construction.
- Any leakage of test data into fitting invalidates the benchmark and forces a re-run.

Begin by loading and exploring the assigned dataset before writing any modelling code.

## 3. Phase 1 — Exploratory Data Analysis

Run extensive EDA to surface meaningful insights from the dataset. Profiling comes before preprocessing, because the decisions in Phase 2 must be traceable to findings here.

Cover at minimum:

- Class distribution and imbalance ratio
- Document length distribution, overall and per class
- Vocabulary size and out-of-vocabulary behaviour between the two splits
- Most frequent and most discriminative terms per class
- Duplicates, nulls, encoding artefacts, and other data quality issues
- Class overlap: which label pairs share vocabulary and are therefore likely to be confused later

Every finding is documented in both the report and the corresponding `.ipynb` notebook, with the plot or table that supports it.

## 4. Phase 2 — Preprocessing

Apply the preprocessing necessary to generate clean data — stopword removal, stemming or lemmatisation, and any other step the EDA justifies.

Requirements:

- Each step is selected on the basis of a specific EDA finding, not habit or convention.
- Stemming versus lemmatisation is a documented decision with a stated reason.
- The pipeline is implemented once as a reusable function and applied identically across all experiments, so representations and models remain comparable.
- Fitted artefacts — vocabularies, IDF weights, encoders — are fitted on training data only and then applied to the test data.

## 5. Phase 3 — Word Representations

All four techniques are implemented:

| Representation | Type | Fitted on |
|---|---|---|
| Bag of Words (BoW) | Sparse count | Training split |
| TF-IDF | Sparse weighted | Training split |
| GloVe | Dense pretrained embeddings | Pretrained vectors mapped to corpus vocabulary |
| Skip-gram | Dense learned embeddings | Trained on the training corpus |

Record the configuration of each: vector dimensionality, vocabulary cut-offs, n-gram range, sequence length and padding strategy, and OOV handling. These choices affect results and belong in the decision record.

## 6. Phase 4 — Model Suite

**Machine Learning models**

- Random Forest
- Logistic Regression
- Naive Bayes

**Neural Network models**

- Deep Neural Network
- SimpleRNN
- GRU
- LSTM
- Bidirectional SimpleRNN
- Bidirectional GRU
- Bidirectional LSTM

Transformer-based and other cutting-edge models are outside the core scope. They may be added as a clearly labelled extra baseline if capacity allows, but never in place of a required model.

## 7. Experiment Matrix

| Representations | Models | Experiments |
|---|---|---|
| BoW, TF-IDF | 3 ML models + Deep Neural Network | 2 × 4 = 8 |
| GloVe, Skip-gram | All 7 Neural Network models | 2 × 7 = 14 |
| **Total** | | **22** |

22 is the floor, not the target — hyperparameter tuning adds runs on top of it.

Plan capacity around this number rather than discovering it late. Parallelise across the team by representation, keep the preprocessing and evaluation code shared so results stay comparable, and start the long neural runs first. A matrix this size cannot be executed in a single sitting.

## 8. Hyperparameter Tuning

Every model is tuned manually, with validation performance guiding each choice.

- Tuning is deliberate: no AutoML, no automated sweeps. Each configuration is chosen, run, and justified by hand.
- Validation performance drives selection. The test set plays no part in tuning.
- Log every trial — configuration, validation score, and outcome — including the settings that failed. Rejected configurations are evidence for the decision record, not waste.
- Fix and record random seeds so reported numbers can be reproduced.
- Vary one axis at a time where practical, so the effect of each change is attributable.

Typical axes: learning rate, hidden units, layer count, dropout, batch size, epochs, embedding trainability, regularisation strength, tree count and depth, smoothing parameters.

## 9. Evaluation

Evaluate every model paired with its word representation technique. Calculate and report for each run:

- Accuracy
- F1-score (macro and/or weighted)
- Confusion matrix
- Classification report

Use both visual and tabular representations so model performance can be compared clearly and effectively. The master comparison table carries all 22 runs with identical columns, so any pairing can be read off directly against any other.

## 10. Comparative Analysis and Decision Record

Close the experimental phase with:

- The best-performing and worst-performing Machine Learning models, identified and highlighted, with the likely cause of each result
- The best-performing and worst-performing Neural Network models, on the same terms
- A detailed comparison between the best-performing ML model and the best-performing NN model — accuracy and F1, training cost, inference cost, model size, and interpretability
- Error analysis: which classes the strongest model confuses, tied back to the class-overlap finding from Phase 1

The report carries the reasons for all decisions made, including the hyperparameter values chosen for each individual model and why they were selected over the alternatives that were tried. Outcomes without reasoning are not a result; they are a log.

## 11. Deliverable — Jupyter Notebook (`.ipynb`)

- Well-organised and clearly structured, following the phase order above.
- Markdown cells used for section headings, explanations, and analysis.
- Well-commented code, written for readability and clarity by a reader who did not build it.
- All plots, tables, and evaluation results embedded within the notebook and rendered.
- Hyperparameter tuning experiments clearly indicated, with results logged accordingly.

## 12. Definition of Done

- [ ] Assigned dataset used exclusively; test split touched only at final evaluation
- [ ] EDA complete, with every finding evidenced by a plot or table
- [ ] Every preprocessing step traceable to an EDA finding
- [ ] All four word representations implemented and configured
- [ ] All ten models implemented
- [ ] All 22 experiments complete, each manually tuned on validation performance
- [ ] Tuning trials logged, seeds fixed, results reproducible
- [ ] Accuracy, F1, confusion matrix, and classification report produced for every run
- [ ] Comparison presented in both visual and tabular form
- [ ] Best and worst ML and NN models identified; best ML vs best NN compared in detail
- [ ] Reasons for all decisions, including hyperparameters, written up
- [ ] Notebook structured, commented, and fully rendered
