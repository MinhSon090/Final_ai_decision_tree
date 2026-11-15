# Report Outline

## 1. Introduction

### 1.1 Motivation

Explain why predicting student performance can help identify students who may need academic support.

### 1.2 Problem Statement

Predict whether a student passes or fails:

- `Pass`: `G3 >= 10`
- `Fail`: `G3 < 10`

This is a binary classification problem.

### 1.3 Project Objective

Build and evaluate an understandable Decision Tree model using basic machine-learning concepts.



## 2. Dataset

### 2.1 Introduction
Introduce the UCI Student Performance dataset and explain that Mathematics and Portuguese are evaluated separately because they are different courses. Briefly report:

- Number of records and attributes.
- Distribution of final grades.
- Number and percentage of Pass/Fail records.
- A few relevant input features.

Describe `G3`, the final grade, and its conversion into the Pass/Fail target:

- `Pass`: `G3 >= 10`
- `Fail`: `G3 < 10`

Mention the class imbalance if the two classes have different sizes.

### 2.2 Preprocessing
Explain the basic preprocessing

Describe the possible use of previous grades:

- **Early prediction:** exclude `G1` and `G2`.
- **Full-feature prediction:** include `G1` and `G2`.

Run and report these settings only after the data loader supports both options.

Finally, explain the stratified 80/20 train-test split. Stratification keeps the Pass/Fail proportions similar in both sets.



## 3. Decision Tree Basics

### 3.1 What Is a Decision Tree?

Explain nodes, branches, conditions, and leaf predictions using a simple example.

### 3.2 How the Tree Chooses a Split

Introduce Gini impurity at a basic level:

`Gini = 1 - sum(p_i^2)`

Explain that the tree chooses splits that make the resulting groups more homogeneous.

Entropy and information gain may be mentioned briefly as alternative concepts, but they do not need a separate experimental analysis.

### 3.3 Preventing Overfitting

Explain the purpose of:

- `max_depth`
- `min_samples_leaf`
- `class_weight="balanced"`

Cost-complexity pruning and `ccp_alpha` can be included as an optional extension, not as the main focus.




## 4. Experiments

### 4.1 Experimental Settings

Describe:

- Course: Mathematics and Portuguese.
- Model: Decision Tree Classifier.
- Train/test split.
- Cross-validation setting.
- Values of `max_depth` that are compared.

Keep the number of configurations small and explain why each configuration is tested.

### 4.2 Evaluation Metrics

Use the following basic metrics:

- Accuracy.
- Precision for Fail.
- Recall for Fail.
- F1-score for Fail.
- Confusion matrix.

ROC-AUC and PR-AUC may be reported as additional metrics if they help explain the results, but they are not required for the main discussion.

### 4.3 Results

Present:

- A compact comparison table for Mathematics and Portuguese.
- The effect of tree depth.
- Confusion matrices.
- One or two representative decision-tree visualizations.
- Feature importance for each course or prediction setting.

Use mean and standard deviation from cross-validation only when they help explain model stability. Avoid listing every value from the summary CSV.

### 4.4 Interpreting the Model

Explain several important features and a few representative tree rules in plain language. Do not claim that feature importance proves causation.


## 6. Limitations

## 7. Conclusion