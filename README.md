# Student Performance Decision Tree

This project predicts whether a student passes or fails a course using the UCI Student Performance dataset and a class-weighted decision tree (Classification).

## Documentation
UCI Student Performance dataset: [Official site](https://archive.ics.uci.edu/dataset/320/student+performance)

## Files

- `main.py`: trains the decision-tree pipeline, evaluates it, and saves metrics, plots, predictions, learning curves, and the tree visualization.
- `dataloader.py`: loads Mathematics, Portuguese, or concatenated course data and creates the binary target from `G3`.
- `result_writer.py`: writes summary metrics and per-sample predictions to CSV files.
- `eda.py`: generates target-distribution, point-biserial correlation, and chi-square analysis outputs.
- `data/student-mat.csv`: Mathematics course data.
- `data/student-por.csv`: Portuguese course data.
- `data/student.txt`: dataset attribute descriptions.
- `data/student-merge.R`: example R code for identifying overlapping students.
- `.docs/report_outline.md`: English report structure aligned with the experiments.
- `outputs/`: generated CSV files and figures.

## Environment

Required packages include:
```powershell
pip install pandas scikit-learn matplotlib scipy
```

## Running the experiments

### 1. Basic cross-validation and holdout evaluation

```powershell
python main.py --subject mat --max-depth 3 --output-dir outputs/mat_depth3
python main.py --subject por --max-depth 3 --output-dir outputs/por_depth3
```

`--subject` selects Mathematics (`mat`), Portuguese (`por`), or both (`both`). `--max-depth` limits tree depth. `--output-dir` keeps each experiment's files separate.

### 2. Compare tree depths

```powershell
python main.py --subject mat --max-depth 3 --output-dir outputs/mat_depth3
python main.py --subject mat --max-depth 4 --output-dir outputs/mat_depth4
python main.py --subject mat --max-depth 5 --output-dir outputs/mat_depth5
python main.py --subject mat --max-depth 6 --output-dir outputs/mat_depth6
```

Repeat the same commands with `--subject por` for Portuguese results.

### 3. Repeated cross-validation

```powershell
python main.py --subject mat --max-depth 3 --folds 10 --repeats 5 --output-dir outputs/mat_repeated
```

This runs five repeats of 10-fold stratified cross-validation on the training partition.

### 4. Regularization and cost-complexity pruning

```powershell
python main.py --subject mat --max-depth 4 --min-samples-leaf 5 --ccp-alpha 0.001 --output-dir outputs/mat_pruned
```

Use different values to compare regularization settings. Hyperparameter selection should be based on cross-validation results.

### 5. Exploratory data analysis

```powershell
python eda.py --subject mat --output-dir outputs/eda/mat
python eda.py --subject por --output-dir outputs/eda/por
```

The EDA command creates target-distribution and statistical-test CSV files and a final-grade distribution plot.


## Evaluation Types in the Summary CSV

The summary CSV contains several evaluation groups. The dataset is divided into 80% training and 20% testing.

- **`10-fold CV`**: Mean and standard deviation of the metrics across stratified cross-validation (CV) folds on the training set. -> This group to report model stability.
- **`Nx repeated M-fold CV`**: Mean and standard deviation across repeated stratified CV runs, when `--repeats` > 1. -> This provides a more stable estimate than a single CV run.
- **`test`**: Metrics from the final model after it is retrained on the complete training partition and evaluated once on the held-out test partition.
- **`test probability`**: Probability-based metrics for identifying failing students: ROC-AUC and PR-AUC.
- **`classification report`**: Class-specific precision, recall, and F1-score for Fail and Pass on the test partition. -> These values provide more detail than the aggregate `test` metrics.
- **`decision tree`**: Model diagnostics, including the number of leaves, actual tree depth, training F1-score, test F1-score, and the train-test F1 gap. The gap helps identify possible overfitting.

**For the main report table, use cross-validation metrics for stability and held-out test metrics for final performance. The classification and tree-diagnostic groups can be used as supporting analysis.**

## Web Application
Requirements packages:
```
pip install Flask engine-python
```

Running website:
```powershell
python .web/app.py
```
