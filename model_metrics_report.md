# Earthquake Classification Model Metrics Report

## Executive Summary

This report presents the performance metrics for 4 machine learning models trained to classify earthquake depths into Shallow (0-70km) and Non-Shallow (>70km) categories.

**Dataset:** 2,887,393 earthquake records (2002-2025)
**Features:** Latitude, Longitude, Magnitude
**Priority Metric:** Recall (Shallow) - Minimizes missed shallow earthquakes

---

## Model Performance Comparison

| Model | Accuracy | Recall (Shallow) | Precision (Shallow) | F1-Score (Shallow) | Training Time |
|-------|----------|------------------|---------------------|-------------------|---------------|
| **Gradient Boosting** 🏆 | **97.42%** | **98.83%** | **98.33%** | **98.58%** | 538.46s |
| KNN | 97.00% | 98.50% | 98.20% | 98.35% | N/A |
| Random Forest | 93.69% | 93.31% | 99.70% | 96.40% | 36.14s |
| Decision Tree | 89.71% | 88.91% | 99.69% | 93.99% | N/A |

---

## Detailed Metrics by Model

### 1. Gradient Boosting (Best Model) 🏆

- **Accuracy:** 97.42%
- **Recall (Shallow):** 98.83% (Best - Misses only 1.17% of shallow earthquakes)
- **Precision (Shallow):** 98.33%
- **F1-Score (Shallow):** 98.58%
- **Training Time:** 538.46 seconds

**Strengths:**
- Highest recall for shallow earthquake detection
- Excellent overall accuracy
- Best F1-score (balanced precision and recall)

**Weaknesses:**
- Longest training time

---

### 2. K-Nearest Neighbors (KNN)

- **Accuracy:** 97.00%
- **Recall (Shallow):** 98.50% (Very close second)
- **Precision (Shallow):** 98.20%
- **F1-Score (Shallow):** 98.35%

**Strengths:**
- Second-best recall for shallow earthquakes
- Excellent overall performance
- High accuracy

**Weaknesses:**
- Slightly lower recall than Gradient Boosting

---

### 3. Random Forest

- **Accuracy:** 93.69%
- **Recall (Shallow):** 93.31%
- **Precision (Shallow):** 99.70% (Highest precision)
- **F1-Score (Shallow):** 96.40%
- **Training Time:** 36.14 seconds (Fastest)

**Strengths:**
- Highest precision (fewest false positives)
- Fastest training time
- Good overall balance

**Weaknesses:**
- Lower recall (misses 6.69% of shallow earthquakes)

---

### 4. Decision Tree

- **Accuracy:** 89.71%
- **Recall (Shallow):** 88.91% (Lowest)
- **Precision (Shallow):** 99.69%
- **F1-Score (Shallow):** 93.99%

**Strengths:**
- Very high precision
- Simplest model
- Easy to interpret

**Weaknesses:**
- Lowest recall (misses 11.09% of shallow earthquakes)
- Lowest overall accuracy

---

## Metric Definitions

### Recall (Shallow)
**What it measures:** Of all actual shallow earthquakes, what percentage did the model correctly identify?

**Formula:** True Positives / (True Positives + False Negatives)

**Importance:** Critical for earthquake early warning systems - missing a shallow earthquake could have serious consequences.

**Best Model:** Gradient Boosting (98.83%)

---

### Precision (Shallow)
**What it measures:** Of all earthquakes predicted as shallow, what percentage were actually shallow?

**Formula:** True Positives / (True Positives + False Positives)

**Importance:** Minimizes false alarms in early warning systems.

**Best Model:** Random Forest (99.70%)

---

### F1-Score (Shallow)
**What it measures:** Harmonic mean of Precision and Recall - balanced performance metric.

**Formula:** 2 × (Precision × Recall) / (Precision + Recall)

**Importance:** Overall measure of classification quality, balancing precision and recall.

**Best Model:** Gradient Boosting (98.58%)

---

### Accuracy
**What it measures:** Overall percentage of correct predictions (both shallow and non-shallow).

**Formula:** (True Positives + True Negatives) / Total Predictions

**Best Model:** Gradient Boosting (97.42%)

---

## Feature Importance

### Gradient Boosting Model
1. **Longitude:** 53.86% (Most important)
2. **Latitude:** 38.93%
3. **Magnitude:** 7.20%

### Random Forest Model
1. **Longitude:** 40.85%
2. **Latitude:** 35.57%
3. **Magnitude:** 23.58%

---

## Recommendations

### For Production Deployment:
**Use Gradient Boosting Classifier**

**Reasons:**
1. Highest recall (98.83%) - Best at catching shallow earthquakes
2. Excellent F1-score (98.58%) - Balanced performance
3. High accuracy (97.42%) - Overall reliability
4. Training time (9 minutes) is acceptable for batch retraining

### Alternative Options:
- **KNN:** If inference speed is critical and 98.50% recall is acceptable
- **Random Forest:** If training time is limited and precision is more important than recall

---

## Dataset Information

- **Total Records:** 2,887,393 earthquakes
- **Time Period:** 2002-2025
- **Features Used:** Latitude, Longitude, Magnitude
- **Class Distribution:**
  - Shallow (0-70km): 90.61%
  - Non-Shallow (>70km): 9.39%

---

## Files Generated

1. `all_models_comparison.csv` - Raw metrics data
2. `earthquake_classification_advanced_results.png` - Visualization charts
3. `earthquake_classification.py` - Initial implementation (KNN + Decision Tree)
4. `earthquake_classification_advanced.py` - Full implementation (all 4 models)

---

**Report Generated:** 2026-01-02
**Data Source:** final_earthquake_data_2002_2025.csv
