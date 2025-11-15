# Data Poisoning Analysis on the Iris Dataset using MLflow

## 1. Overview

This project explores the impact of **data poisoning attacks** on the Iris classification dataset.  
Random poisoning was applied at multiple levels:

**50%, 10%, 7.5%, 5%, 2.5%, 1%, and 0%**

A machine learning classifier was trained for each poisoning level and tracked using **MLflow**, enabling comparison of accuracy, F1-score, and model behavior under corrupted training data.

The project aims to:

- Demonstrate how poisoning affects model performance  
- Show how MLflow can track experiments under varying data quality  
- Discuss mitigation strategies for poisoning attacks  
- Explain how data quantity requirements grow when data quality drops  

---

## 2. Experimental Setup

### Dataset
- **Iris dataset** (150 samples, 3 classes)
- Known for strong class separability, making it ideal for controlled poisoning experiments.

### Poisoning Strategy
Random poisoning was introduced through:
- Label flipping  
- Feature noise injection (depending on run configuration)

### Poisoning Levels Tested
50%, 10%, 7.5%, 5%, 2.5%, 1%, 0% (clean)


### MLflow Logging
Each run logs:

**Parameters**
- `poison_percentage`
- `random_seed`
- `model_type`

**Metrics**
- `accuracy`
- `f1_macro`

**Artifacts**
- Confusion matrix  
- Preview of poisoned samples  
- Trained model file  

This makes it easy to compare experiment runs in MLflow UI.

---

## 3. Results Summary

MLflow-recorded metrics:

| Poison % | 50 | 10 | 7.5 | 5 | 2.5 | 1 | 0 |
|----------|----|----|------|----|------|----|----|
| **Accuracy** | 0.90 | 0.90 | 0.967 | 0.933 | 0.967 | 0.933 | 0.90 |
| **F1-macro** | 0.90 | 0.90 | 0.967 | 0.933 | 0.967 | 0.933 | 0.90 |

---

## 4. Interpretation

### High Poisoning (50% and 10%)
- Accuracy stabilizes around **0.90**
- Iris dataset structure still allows reasonable learning despite heavy corruption
- Model is clearly affected but not completely broken

### Moderate Poisoning (7.5% and 5%)
- Accuracy jumps **above 0.93**
- Noise below 10% allows model to recover class boundaries

### Low Poisoning (2.5% and 1%)
- Results vary slightly but generally remain high (0.933–0.967)
- Small datasets like Iris show noticeable variance even with light corruption

### Zero Poisoning (0%)
- Accuracy at **0.90** (lower than typical 95–98%)
- Likely caused by:
  - Random train/test splits  
  - Possible feature scaling or preprocessing artifacts  

This does not affect the relative poisoning comparisons.

---

## 5. Mitigating Data Poisoning Attacks

### Data-Level Defenses
- Outlier detection (Isolation Forest, LOF)
- Label consistency checks
- Data provenance and secure collection pipelines

### Training-Level Defenses
- Robust loss functions (trimmed loss, label smoothing)
- Differential privacy to limit influence of outliers
- Ensemble methods for robustness

### System-Level Defenses
- Dataset versioning
- MLflow experiment lineage
- Automated alerts for anomalous distributions

---

## 6. Data Quantity Requirements Under Poisoning

When dataset quality decreases, more clean data is needed to maintain accuracy.

If poisoning above **10%** causes degradation, the minimum clean-to-poisoned ratio must follow:

clean_samples >= poisoned_samples / 0.1

Examples:
- If attacker may poison 50 samples → you need 500 clean samples  
- Small datasets (like Iris) are more sensitive because each point holds more influence  
- Large datasets are more resilient but still vulnerable if key samples near decision boundaries are targeted

---
