# Earthquake Depth Classification - Implementation Plan

## Project Overview

**Objective**: Build ML classifiers (KNN & Decision Tree) to predict earthquake depth categories with focus on shallow earthquake detection.

**Dataset**: final_earthquake_data_2002_2025.csv (2.9M records)

**Target**: Binary classification - "Shallow" vs "Non-Shallow" (combined Intermediate + Deep)

**Key Metrics**:
- Accuracy (overall correctness)
- **Recall for Shallow class** (critical - minimize false negatives for shallow earthquakes)

---

## 1. Dataset Analysis Summary

### Current State
- **Total Records**: 2,921,771 earthquakes (2002-2025)
- **Features**: 28 columns including Latitude, Longitude, Depth, Magnitude, temporal features
- **Existing depth_category**: Already categorized as Shallow/Intermediate/Deep
- **Distribution** (approximate from sample):
  - Shallow: ~92,136 (largest class - majority)
  - Intermediate: ~10,697
  - Deep: ~11,382
  - Small: 2,696,767 (magnitude category - ignore)
  - Great/Major/Moderate/Strong: magnitude categories (ignore)

### Depth Category Standards (Seismology)
```
Shallow:       0-70 km depth
Intermediate:  70-300 km depth
Deep:          300+ km depth
```

**Note**: Dataset already has `depth_category` column. We'll validate against standard ranges.

---

## 2. Binary Classification Strategy

### Target Variable Transformation
```
Original          → Binary Target
---------------------------------
Shallow           → 1 (Positive class - focus for Recall)
Intermediate      → 0 (Negative class)
Deep              → 0 (Negative class)
```

**Rationale**: Shallow earthquakes more hazardous (closer to surface), require high detection rate.

---

## 3. Feature Engineering Plan

### 3.1 Primary Features (Geographic + Physical)
| Feature | Type | Justification |
|---------|------|---------------|
| Latitude | Continuous | Tectonic plate boundaries correlation |
| Longitude | Continuous | Geographic fault line patterns |
| Magnitude | Continuous | Energy release related to depth |
| Depth | **TARGET** | Direct classification target |

### 3.2 Derived Features (Optional - Test Impact)
| Feature | Calculation | Purpose |
|---------|-------------|---------|
| Distance from equator | abs(Latitude) | Subduction zone patterns |
| Hour (cyclical) | sin/cos transformation | Temporal patterns if exist |
| Day of year (cyclical) | sin/cos transformation | Seasonal patterns |
| Energy (if available) | Already computed | Physical property |

### 3.3 Features to Exclude
- Categorical IDs: `id`, `net`, `locationSource`, `magSource`
- Text fields: `place`, `updated`, `Timestamp`
- Redundant: `year`, `month`, `day` (if using cyclical encoding)
- Metadata: `status`, `horizontalError`, `depthError`, `nst`, `gap`, `rms`

### 3.4 Feature Scaling
**Required for KNN** (distance-based algorithm):
- StandardScaler: (X - mean) / std
- Apply after train/test split to prevent data leakage

**Optional for Decision Tree** (scale-invariant):
- Test both scaled and unscaled versions

---

## 4. Data Preprocessing Pipeline

### 4.1 Data Cleaning
```python
STEPS:
1. Load CSV (handle large file - chunking if memory issue)
2. Filter valid records:
   - depth_category in ['Shallow', 'Intermediate', 'Deep']
   - Remove rows with missing critical features
3. Remove duplicates based on (Timestamp, Latitude, Longitude, Depth)
4. Handle outliers:
   - Depth: cap at 800 km (rare ultra-deep events)
   - Magnitude: keep -1 to 10 range
   - Latitude: [-90, 90]
   - Longitude: [-180, 180]
```

### 4.2 Target Variable Creation
```python
# Binary encoding
df['is_shallow'] = (df['depth_category'] == 'Shallow').astype(int)
```

### 4.3 Feature Selection
```python
FEATURES_BASE = ['Latitude', 'Longitude', 'Magnitude']
FEATURES_DERIVED = ['energy', 'hour_sin', 'hour_cos', 'dayofyear_sin', 'dayofyear_cos']

# Start with base, add derived after baseline
X = df[FEATURES_BASE]
y = df['is_shallow']
```

### 4.4 Train/Test Split Strategy
```
- Split ratio: 80% train, 20% test
- Stratified split (preserve class distribution)
- Random state: 42 (reproducibility)
- Handle class imbalance if exists (check distribution)
```

### 4.5 Feature Scaling
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Use training statistics
```

---

## 5. Model Implementation

### 5.1 K-Nearest Neighbors (KNN)

**Hyperparameters to Tune**:
```python
KNN_PARAMS = {
    'n_neighbors': [3, 5, 7, 9, 11, 15, 20],  # Test different k values
    'weights': ['uniform', 'distance'],        # Distance-weighted voting
    'metric': ['euclidean', 'manhattan'],      # Distance metrics
    'algorithm': ['auto']                       # Let sklearn choose
}
```

**Implementation Steps**:
```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV

# 1. Baseline model
knn_baseline = KNeighborsClassifier(n_neighbors=5)
knn_baseline.fit(X_train_scaled, y_train)

# 2. Hyperparameter tuning (5-fold CV)
knn_grid = GridSearchCV(
    KNeighborsClassifier(),
    param_grid=KNN_PARAMS,
    cv=5,
    scoring=['accuracy', 'recall'],  # Multi-metric
    refit='recall'                    # Optimize for recall
)
knn_grid.fit(X_train_scaled, y_train)
knn_best = knn_grid.best_estimator_
```

**KNN Considerations**:
- Requires scaled features (already handled)
- Computationally expensive on large datasets (2.9M records)
- **Optimization**: Consider random sampling for training (500k-1M samples) if too slow
- Memory-intensive: store all training data

### 5.2 Decision Tree Classifier

**Hyperparameters to Tune**:
```python
DT_PARAMS = {
    'max_depth': [5, 10, 15, 20, None],       # Tree depth control
    'min_samples_split': [2, 10, 50, 100],    # Minimum samples to split
    'min_samples_leaf': [1, 5, 10, 20],       # Minimum samples in leaf
    'criterion': ['gini', 'entropy'],         # Splitting criterion
    'class_weight': ['balanced', None]        # Handle imbalance
}
```

**Implementation Steps**:
```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV

# 1. Baseline model
dt_baseline = DecisionTreeClassifier(random_state=42)
dt_baseline.fit(X_train, y_train)  # No scaling needed

# 2. Hyperparameter tuning (5-fold CV)
dt_grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid=DT_PARAMS,
    cv=5,
    scoring=['accuracy', 'recall'],
    refit='recall'
)
dt_grid.fit(X_train, y_train)
dt_best = dt_grid.best_estimator_
```

**Decision Tree Considerations**:
- No feature scaling required
- Fast training and prediction
- Interpretable: can visualize decision rules
- Prone to overfitting (tune max_depth, min_samples_split)
- Feature importance analysis available

---

## 6. Evaluation Strategy

### 6.1 Primary Metrics

**Accuracy**:
```python
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
```

**Recall for Shallow Class** (Critical):
```python
from sklearn.metrics import recall_score
recall_shallow = recall_score(y_test, y_pred, pos_label=1)
```
- Minimize False Negatives (shallow earthquakes classified as non-shallow)
- High recall = fewer missed shallow earthquakes

### 6.2 Comprehensive Evaluation

```python
from sklearn.metrics import classification_report, confusion_matrix

# 1. Classification Report (Precision, Recall, F1 per class)
print(classification_report(y_test, y_pred,
                            target_names=['Non-Shallow', 'Shallow']))

# 2. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
"""
                Predicted
                0    1
Actual  0     TN   FP
        1     FN   TP  <- Minimize FN (maximize Recall)
"""

# 3. Additional metrics
from sklearn.metrics import precision_score, f1_score, roc_auc_score

precision_shallow = precision_score(y_test, y_pred)
f1_shallow = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])  # If probabilities available
```

### 6.3 Model Comparison Framework

| Model | Accuracy | Recall (Shallow) | Precision | F1-Score | Training Time | Prediction Time |
|-------|----------|------------------|-----------|----------|---------------|-----------------|
| KNN Baseline | ? | ? | ? | ? | ? | ? |
| KNN Tuned | ? | ? | ? | ? | ? | ? |
| DT Baseline | ? | ? | ? | ? | ? | ? |
| DT Tuned | ? | ? | ? | ? | ? | ? |

**Selection Criteria**:
1. **Primary**: Highest Recall for Shallow class
2. **Secondary**: Acceptable Accuracy (>85%)
3. **Tertiary**: Training/prediction efficiency

### 6.4 Cross-Validation Analysis

```python
from sklearn.model_selection import cross_val_score

# 5-fold CV for both metrics
cv_accuracy = cross_val_score(model, X_train_scaled, y_train,
                               cv=5, scoring='accuracy')
cv_recall = cross_val_score(model, X_train_scaled, y_train,
                             cv=5, scoring='recall')

print(f"CV Accuracy: {cv_accuracy.mean():.4f} (+/- {cv_accuracy.std():.4f})")
print(f"CV Recall: {cv_recall.mean():.4f} (+/- {cv_recall.std():.4f})")
```

---

## 7. Implementation Tasks (TODO)

### Phase 1: Data Exploration & Preprocessing
**Priority**: P0 (Foundation)

- [ ] **Task 1.1**: Load and inspect dataset
  - Read CSV with pandas (use chunksize if memory issues)
  - Verify column names and data types
  - Check for missing values per column
  - Display first/last 10 rows

- [ ] **Task 1.2**: Validate existing depth categories
  - Verify `depth_category` values match expected labels
  - Cross-check depth ranges (Shallow: 0-70km, Intermediate: 70-300km, Deep: 300+km)
  - Identify misclassified records if any

- [ ] **Task 1.3**: Exploratory Data Analysis (EDA)
  - Class distribution: count Shallow vs Intermediate vs Deep
  - Statistical summary: mean, std, min, max for numeric features
  - Visualize depth distribution (histogram)
  - Check correlation between features (heatmap)
  - Identify outliers (boxplots for Latitude, Longitude, Magnitude, Depth)

- [ ] **Task 1.4**: Data cleaning
  - Remove rows with missing critical features (Latitude, Longitude, Depth, Magnitude)
  - Filter depth_category to ['Shallow', 'Intermediate', 'Deep'] only
  - Remove duplicates based on (Timestamp, Latitude, Longitude, Depth)
  - Cap outliers: Depth max 800km, Magnitude [-1, 10], Lat/Lon valid ranges
  - Save cleaned dataset to `cleaned_earthquake_data.csv`

### Phase 2: Feature Engineering
**Priority**: P0 (Foundation)

- [ ] **Task 2.1**: Create binary target variable
  - Add column `is_shallow`: 1 if Shallow, 0 otherwise
  - Verify class balance (print counts and percentages)

- [ ] **Task 2.2**: Select baseline features
  - Extract `FEATURES_BASE = ['Latitude', 'Longitude', 'Magnitude']`
  - Check for missing values in selected features
  - Create X (features) and y (target) dataframes

- [ ] **Task 2.3**: Feature engineering (optional - test later)
  - Create `distance_from_equator = abs(Latitude)`
  - Cyclical encoding for hour: `hour_sin`, `hour_cos`
  - Cyclical encoding for day of year: `dayofyear_sin`, `dayofyear_cos`
  - Include `energy` if available and non-null

- [ ] **Task 2.4**: Train/test split
  - Split data: 80% train, 20% test (stratified on `is_shallow`)
  - Set random_state=42 for reproducibility
  - Verify class distribution preserved in train/test sets
  - Print dataset sizes

### Phase 3: Data Preprocessing for Models
**Priority**: P0 (Foundation)

- [ ] **Task 3.1**: Feature scaling for KNN
  - Initialize StandardScaler
  - Fit scaler on X_train only (prevent data leakage)
  - Transform both X_train and X_test
  - Save scaler object for future use (pickle)

- [ ] **Task 3.2**: Prepare unscaled data for Decision Tree
  - Keep original X_train and X_test (no scaling needed)
  - Verify data ready for DT training

### Phase 4: Baseline Models
**Priority**: P1 (Quick validation)

- [ ] **Task 4.1**: KNN baseline model
  - Initialize KNeighborsClassifier(n_neighbors=5)
  - Train on X_train_scaled, y_train
  - Predict on X_test_scaled
  - Calculate accuracy and recall for shallow class
  - Print classification report and confusion matrix
  - Record training and prediction time

- [ ] **Task 4.2**: Decision Tree baseline model
  - Initialize DecisionTreeClassifier(random_state=42)
  - Train on X_train (unscaled), y_train
  - Predict on X_test (unscaled)
  - Calculate accuracy and recall for shallow class
  - Print classification report and confusion matrix
  - Record training and prediction time

- [ ] **Task 4.3**: Baseline comparison
  - Create comparison table (Accuracy, Recall, Precision, F1, Time)
  - Identify better performing baseline
  - Document findings in results file

### Phase 5: Hyperparameter Tuning
**Priority**: P1 (Optimization)

- [ ] **Task 5.1**: KNN hyperparameter tuning
  - Define param_grid: n_neighbors, weights, metric
  - GridSearchCV with 5-fold CV, scoring=['accuracy', 'recall'], refit='recall'
  - Fit on X_train_scaled, y_train
  - Extract best_params_ and best_score_
  - Predict on test set with best model
  - Calculate all metrics
  - **Optimization**: If training too slow (>30min), sample 500k-1M records

- [ ] **Task 5.2**: Decision Tree hyperparameter tuning
  - Define param_grid: max_depth, min_samples_split, min_samples_leaf, criterion, class_weight
  - GridSearchCV with 5-fold CV, scoring=['accuracy', 'recall'], refit='recall'
  - Fit on X_train, y_train
  - Extract best_params_ and best_score_
  - Predict on test set with best model
  - Calculate all metrics

- [ ] **Task 5.3**: Cross-validation analysis
  - Perform 5-fold CV on best KNN model (accuracy and recall)
  - Perform 5-fold CV on best DT model (accuracy and recall)
  - Print mean and std for both metrics per model
  - Check for overfitting (train vs validation performance gap)

### Phase 6: Advanced Evaluation
**Priority**: P2 (Deep analysis)

- [ ] **Task 6.1**: Confusion matrix visualization
  - Create heatmap for KNN confusion matrix
  - Create heatmap for DT confusion matrix
  - Analyze FN (false negatives - missed shallow earthquakes)
  - Analyze FP (false positives - incorrectly flagged as shallow)

- [ ] **Task 6.2**: ROC curve and AUC
  - Calculate predicted probabilities for both models
  - Plot ROC curve for KNN
  - Plot ROC curve for DT
  - Calculate AUC score for both
  - Compare discriminative ability

- [ ] **Task 6.3**: Feature importance analysis (Decision Tree)
  - Extract feature_importances_ from best DT model
  - Plot bar chart of feature importance
  - Identify most influential features for depth classification
  - Document insights

- [ ] **Task 6.4**: Error analysis
  - Extract misclassified samples (FN and FP)
  - Analyze characteristics: depth ranges, magnitude, geographic patterns
  - Identify potential patterns in errors
  - Suggest improvements

### Phase 7: Model Optimization (If Needed)
**Priority**: P3 (Enhancement)

- [ ] **Task 7.1**: Test derived features
  - Re-train both models with FEATURES_DERIVED added
  - Compare performance to baseline features
  - Keep features if Recall improves

- [ ] **Task 7.2**: Handle class imbalance (if exists)
  - Check class distribution (if Shallow < 40% or > 60%)
  - Test SMOTE (synthetic minority oversampling)
  - Test class_weight='balanced' in models
  - Compare performance

- [ ] **Task 7.3**: Ensemble approach (optional)
  - Combine KNN and DT predictions (voting classifier)
  - Compare ensemble performance
  - Select best final model

### Phase 8: Final Evaluation & Documentation
**Priority**: P1 (Required)

- [ ] **Task 8.1**: Final model comparison
  - Create comprehensive comparison table
  - Include all metrics: Accuracy, Recall, Precision, F1, AUC
  - Include computational costs: training time, prediction time
  - Recommend best model based on Recall priority

- [ ] **Task 8.2**: Save models and artifacts
  - Save best KNN model (pickle)
  - Save best DT model (pickle)
  - Save scaler object (pickle)
  - Save feature list used
  - Save test set predictions

- [ ] **Task 8.3**: Generate visualizations
  - Confusion matrices (both models)
  - ROC curves (both models)
  - Feature importance (DT)
  - Class distribution plots
  - Save all plots as PNG files

- [ ] **Task 8.4**: Write final report
  - Executive summary (objectives, approach, results)
  - Data preprocessing steps
  - Model selection rationale
  - Hyperparameter tuning results
  - Performance comparison
  - Key findings and insights
  - Limitations and future work
  - Recommendations

---

## 8. File Structure

```
DS/
├── final_earthquake_data_2002_2025.csv          # Original dataset
├── cleaned_earthquake_data.csv                   # After preprocessing
├── earthquake_classification.ipynb               # Main notebook
├── models/
│   ├── knn_best_model.pkl                       # Saved KNN model
│   ├── dt_best_model.pkl                        # Saved DT model
│   └── scaler.pkl                               # StandardScaler object
├── results/
│   ├── knn_predictions.csv                      # Test predictions
│   ├── dt_predictions.csv                       # Test predictions
│   ├── model_comparison.csv                     # Metrics table
│   └── error_analysis.csv                       # Misclassified samples
├── visualizations/
│   ├── confusion_matrix_knn.png
│   ├── confusion_matrix_dt.png
│   ├── roc_curve_comparison.png
│   ├── feature_importance_dt.png
│   └── class_distribution.png
└── FINAL_REPORT.md                              # Comprehensive report
```

---

## 9. Success Criteria

### Minimum Acceptable Performance
- **Recall for Shallow class**: ≥ 90% (minimize missed shallow earthquakes)
- **Overall Accuracy**: ≥ 85%
- **F1-Score**: ≥ 0.85

### Stretch Goals
- **Recall for Shallow class**: ≥ 95%
- **Overall Accuracy**: ≥ 90%
- **Training time**: < 10 minutes on full dataset

---

## 10. Risk Mitigation

| Risk | Mitigation Strategy |
|------|---------------------|
| **Large dataset (2.9M records)** | Use chunking for reading, sample for KNN if needed |
| **Class imbalance** | Stratified split, test class_weight parameter, SMOTE |
| **KNN slow training/prediction** | Sample training data (500k-1M), use algorithm='kd_tree' |
| **Overfitting (Decision Tree)** | Tune max_depth, min_samples_split, use CV |
| **Low recall on minority class** | Refit='recall' in GridSearch, adjust decision threshold |
| **Memory issues** | Process in chunks, use dtype optimization, sample data |

---

## 11. Dependencies

```python
# Core libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    classification_report, confusion_matrix, roc_curve, roc_auc_score
)

# Utilities
import pickle
import time
import warnings
warnings.filterwarnings('ignore')

# Optional
from imblearn.over_sampling import SMOTE  # If class imbalance exists
```

---

## 12. Timeline Estimate

| Phase | Tasks | Estimated Time |
|-------|-------|----------------|
| Phase 1: Data Exploration | 1.1 - 1.4 | 2-3 hours |
| Phase 2: Feature Engineering | 2.1 - 2.4 | 1-2 hours |
| Phase 3: Preprocessing | 3.1 - 3.2 | 30 mins |
| Phase 4: Baseline Models | 4.1 - 4.3 | 1-2 hours |
| Phase 5: Hyperparameter Tuning | 5.1 - 5.3 | 3-5 hours (GridSearch) |
| Phase 6: Advanced Evaluation | 6.1 - 6.4 | 2-3 hours |
| Phase 7: Optimization | 7.1 - 7.3 | 2-3 hours (if needed) |
| Phase 8: Documentation | 8.1 - 8.4 | 2-3 hours |
| **TOTAL** | | **15-20 hours** |

---

## 13. Key Considerations

### Why Recall is Critical for Shallow Earthquakes
- **Public Safety**: Shallow earthquakes cause more surface damage
- **Early Warning Systems**: Need high detection rate for timely alerts
- **False Negatives Cost**: Missing a shallow earthquake is worse than false alarm
- **Trade-off**: May accept slightly lower precision if recall improves

### Model Selection Rationale
1. **KNN**:
   - Pros: Simple, no training phase, works well with geographic data
   - Cons: Slow prediction, memory-intensive, sensitive to scale

2. **Decision Tree**:
   - Pros: Fast, interpretable, handles non-linear relationships, feature importance
   - Cons: Prone to overfitting, may need ensemble for best performance

### Expected Challenges
1. **Large dataset handling**: May need sampling or chunking
2. **Geographic patterns**: Latitude/Longitude may need feature engineering (e.g., distance to fault lines)
3. **Magnitude-depth correlation**: May cause multicollinearity, monitor feature importance
4. **Temporal patterns**: May be weak, test cyclical encoding impact

---

## 14. Questions to Resolve During Implementation

1. **Class balance**: Is Shallow class balanced? (Need actual distribution from full dataset)
2. **KNN performance**: Can we use full dataset or need sampling?
3. **Feature sufficiency**: Are 3 base features enough or need derived features?
4. **Decision threshold**: Should we adjust classification threshold to maximize recall?
5. **Cross-validation strategy**: 5-fold enough or need stratified K-fold?

---

## Next Steps

1. Start with **Phase 1, Task 1.1**: Load dataset and verify structure
2. Progress sequentially through tasks
3. Document all findings in Jupyter notebook
4. Update this plan if new insights emerge during implementation

**Note**: This plan prioritizes **Recall for Shallow class** while maintaining acceptable overall accuracy. All decisions during implementation should favor higher recall over other metrics.
