# Research Report: Random Forest for Earthquake Depth Classification

**Research Date:** 2026-01-02
**Context:** Binary classification (Shallow 0-70km vs Non-Shallow >70km), 2.9M records, Features: Lat/Long/Magnitude

## Executive Summary

Random Forest is highly suitable for earthquake depth classification, offering superior performance over single Decision Trees through ensemble averaging. Handles 2.9M records efficiently, provides feature importance insights, and excels at recall optimization through class weighting and probability threshold tuning. Complements existing KNN (instance-based) and Decision Tree (single model) by combining multiple trees with bootstrap aggregation (bagging).

Key advantages: robust to outliers, handles non-linear geographic patterns, built-in feature importance, minimal hyperparameter tuning, parallelizable training.

## Key Findings

### 1. Algorithm Overview

**Random Forest = Ensemble of Decision Trees**

- Trains N independent decision trees on random subsets of data (bootstrap sampling)
- Each tree uses random subset of features at each split (feature bagging)
- Final prediction: majority vote (classification) or average (regression)
- Reduces overfitting compared to single Decision Tree
- **Bagging vs Boosting:** RF uses bagging (parallel, independent trees), unlike boosting (sequential, dependent trees)

### 2. Why Random Forest Complements KNN & Decision Tree

| Aspect | KNN | Decision Tree | Random Forest |
|--------|-----|--------------|---------------|
| Learning Type | Instance-based (lazy) | Tree-based (eager) | Ensemble bagging |
| Decision Boundary | Local neighborhoods | Axis-aligned splits | Multiple tree combinations |
| Overfitting | Low (smoothing) | High (deep trees) | Low (averaging) |
| Feature Importance | No | Yes | Yes (averaged) |
| Geographic Patterns | Good for clusters | Good for regions | Excellent for complex patterns |
| Training Speed | Fast | Very fast | Moderate (parallel trees) |
| Prediction Speed | Slow (distance calc) | Very fast | Fast |

**Complementary Value:**
- KNN captures local geographic clusters
- Single DT finds simple regional boundaries
- RF discovers complex multi-dimensional patterns through ensemble wisdom

### 3. Advantages for 2.9M Geographic Records

**Scalability:**
- Handles large datasets efficiently with parallel tree training
- Each tree trains on ~63% of data (bootstrap sampling)
- Memory efficient: trees can be trained independently
- sklearn implementation supports `n_jobs=-1` for multi-core parallelization

**Geographic Feature Handling:**
- Naturally handles non-linear latitude/longitude boundaries
- Discovers complex earthquake depth patterns (e.g., subduction zones, fault lines)
- No need for feature scaling (unlike KNN)
- Robust to outliers in magnitude data

**Feature Importance:**
- Reveals which features (Lat/Long/Mag) contribute most to depth prediction
- Helps understand earthquake geology: e.g., certain latitudes correlate with shallow quakes

### 4. Recall Optimization Techniques

**Priority:** Maximize recall for Shallow class (minimize false negatives)

**Method 1: Class Weight Balancing**
```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    class_weight='balanced',  # Auto-adjusts for class imbalance
    # or manually: class_weight={0: 1, 1: 5}  # Penalize shallow misclassification more
)
```

**Method 2: Probability Threshold Tuning**
```python
# Default threshold = 0.5, lower it to increase recall
y_proba = rf.predict_proba(X_test)[:, 1]  # Probability of Shallow class
threshold = 0.3  # Lower = more predictions as Shallow = higher recall
y_pred_tuned = (y_proba >= threshold).astype(int)
```

**Method 3: Bootstrap Sample Weighting**
```python
rf = RandomForestClassifier(
    max_samples=0.7,  # Use 70% of data per tree (reduces correlation between trees)
)
```

### 5. Hyperparameter Tuning Strategy

**Key Hyperparameters for Recall:**

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    # Number of trees (more = better, diminishing returns after 100-500)
    'n_estimators': [100, 200, 300, 500],

    # Max depth (prevent overfitting, None allows full growth)
    'max_depth': [10, 20, 30, None],

    # Min samples to split (higher = more conservative, prevents overfitting)
    'min_samples_split': [2, 5, 10, 50, 100],

    # Min samples per leaf (higher = smoother decision boundaries)
    'min_samples_leaf': [1, 2, 5, 10],

    # Max features per split (sqrt is default for classification)
    'max_features': ['sqrt', 'log2', None],  # None = use all 3 features

    # Class weighting
    'class_weight': ['balanced', 'balanced_subsample', {0: 1, 1: 3}],

    # Bootstrap sampling
    'bootstrap': [True],
    'max_samples': [0.6, 0.7, 0.8, None],
}

# Use recall as scoring metric
rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid,
    scoring='recall',  # Optimize for Shallow class recall
    cv=5,
    verbose=2
)
```

**Recommended Starting Point:**
```python
rf_baseline = RandomForestClassifier(
    n_estimators=200,           # Good balance: performance vs speed
    max_depth=20,               # Prevent overfitting on 2.9M records
    min_samples_split=100,      # Require sufficient samples for split
    min_samples_leaf=50,        # Smooth decision boundaries
    max_features='sqrt',        # sqrt(3) ≈ 2 features per split
    class_weight='balanced',    # Handle class imbalance
    max_samples=0.7,            # 70% bootstrap sampling
    n_jobs=-1,                  # Use all CPU cores
    random_state=42,
    verbose=1
)
```

### 6. Implementation Best Practices

**Full Pipeline:**

```python
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# 1. Load data (already done in existing code)
# X = df[['Latitude', 'Longitude', 'Magnitude']].values
# y = (df['Depth'] <= 70).astype(int)

# 2. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Train Random Forest (NO SCALING NEEDED)
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=100,
    min_samples_leaf=50,
    class_weight='balanced',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

print("Training Random Forest...")
rf.fit(X_train, y_train)

# 4. Predict
y_pred_rf = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:, 1]

# 5. Evaluate
rf_recall = recall_score(y_test, y_pred_rf, pos_label=1)
print(f"Random Forest Recall (Shallow): {rf_recall:.4f}")
print(classification_report(y_test, y_pred_rf, target_names=['Non-Shallow', 'Shallow']))

# 6. Feature Importance
feature_names = ['Latitude', 'Longitude', 'Magnitude']
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

print("\nFeature Importances:")
for i, idx in enumerate(indices):
    print(f"{i+1}. {feature_names[idx]}: {importances[idx]:.4f}")

# 7. Optional: Threshold Tuning for Higher Recall
from sklearn.metrics import precision_recall_curve
precision, recall, thresholds = precision_recall_curve(y_test, y_proba_rf)

# Find threshold for 99% recall
target_recall = 0.99
threshold_idx = np.argmax(recall >= target_recall)
optimal_threshold = thresholds[threshold_idx]

y_pred_tuned = (y_proba_rf >= optimal_threshold).astype(int)
tuned_recall = recall_score(y_test, y_pred_tuned, pos_label=1)
print(f"\nTuned Recall (threshold={optimal_threshold:.3f}): {tuned_recall:.4f}")
```

### 7. Performance Characteristics

**Training Time (2.9M records):**
- Single tree: ~2-5 seconds
- 200 trees with n_jobs=-1: ~5-15 minutes (depends on CPU cores)
- Memory: ~2-5 GB (model size)

**Prediction Time:**
- ~10-50ms for 580K test samples
- Much faster than KNN (no distance calculations)

**Expected Performance:**
- Accuracy: 95-98% (likely between KNN and DT)
- Recall: 95-99% (tunable via class_weight and threshold)
- Precision: May decrease if recall is maximized

## Comparative Analysis

### Random Forest vs Decision Tree

**RF Advantages:**
- Higher accuracy through ensemble averaging
- Better generalization (less overfitting)
- More stable predictions
- Feature importance more reliable

**DT Advantages:**
- Faster training
- More interpretable (single tree)
- Smaller model size

### Random Forest vs KNN

**RF Advantages:**
- Much faster prediction
- Handles large datasets better
- Provides feature importance
- No need for feature scaling

**KNN Advantages:**
- Simpler concept
- No training time
- Better for very local patterns

## Implementation Recommendations

### Integration with Existing Code

**Add to `earthquake_classification.py`:**

```python
# After Decision Tree section, add:

# Step 8: Train and evaluate Random Forest model
print("\n[8/9] Training Random Forest Classifier...")
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=100,
    min_samples_leaf=50,
    max_features='sqrt',
    class_weight='balanced',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

# Random Forest does NOT need scaling (tree-based model)
rf.fit(X_train, y_train)
print("✓ Random Forest model trained")

y_pred_rf = rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, y_pred_rf)
rf_recall_shallow = recall_score(y_test, y_pred_rf, pos_label=1)
rf_precision_shallow = precision_score(y_test, y_pred_rf, pos_label=1)
rf_f1_shallow = f1_score(y_test, y_pred_rf, pos_label=1)

print(f"\nRandom Forest Results:")
print(f"  Accuracy: {rf_accuracy:.4f}")
print(f"  Recall (Shallow): {rf_recall_shallow:.4f} ⭐")
print(f"  Precision (Shallow): {rf_precision_shallow:.4f}")
print(f"  F1-Score (Shallow): {rf_f1_shallow:.4f}")

# Feature Importance
feature_names = ['Latitude', 'Longitude', 'Magnitude']
importances = rf.feature_importances_
print("\nFeature Importances:")
for name, imp in zip(feature_names, importances):
    print(f"  {name}: {imp:.4f}")

# Update comparison to include RF
comparison_df = pd.DataFrame({
    'Model': ['KNN', 'Decision Tree', 'Random Forest'],
    'Accuracy': [knn_accuracy, dt_accuracy, rf_accuracy],
    'Recall (Shallow)': [knn_recall_shallow, dt_recall_shallow, rf_recall_shallow],
    'Precision (Shallow)': [knn_precision_shallow, dt_precision_shallow, rf_precision_shallow],
    'F1-Score (Shallow)': [knn_f1_shallow, dt_f1_shallow, rf_f1_shallow]
})
```

## Common Pitfalls

1. **Over-tuning n_estimators:** Beyond 200-500 trees, gains are minimal, training time increases
2. **Ignoring class_weight:** For imbalanced data, always use `class_weight='balanced'`
3. **Unnecessary scaling:** Random Forest doesn't need StandardScaler (wastes time)
4. **Too shallow trees:** `max_depth` too small → underfitting
5. **Too deep trees:** `max_depth=None` with small `min_samples_split` → overfitting
6. **Not using n_jobs=-1:** Missing out on parallel speedup

## Expected Results for Earthquake Dataset

**Predictions:**
- **Accuracy:** 96-97% (between KNN's 97% and DT's 89%)
- **Recall (Shallow):** 96-98% (close to KNN's 98.5%)
- **Precision (Shallow):** 95-97%
- **F1-Score:** 96-97%

**Feature Importance (likely ranking):**
1. **Latitude** (highest): Earthquake depth strongly correlates with tectonic plate boundaries
2. **Longitude** (medium): Geographic location matters
3. **Magnitude** (lowest): Weak correlation with depth

## Conclusion

Random Forest is **HIGHLY RECOMMENDED** for earthquake depth classification because:

1. ✅ Handles 2.9M records efficiently with parallel training
2. ✅ Complements KNN (ensemble vs instance-based) and DT (multiple vs single tree)
3. ✅ Excellent recall optimization via class_weight and threshold tuning
4. ✅ Provides interpretable feature importance for earthquake geology insights
5. ✅ Robust to outliers and non-linear geographic patterns
6. ✅ No feature scaling needed (unlike KNN)
7. ✅ Expected recall: 96-98% (competitive with KNN's 98.5%)

**Next Steps:**
1. Implement RF in earthquake_classification.py
2. Compare with KNN/DT on same test set
3. Analyze feature importance to understand depth patterns
4. Consider threshold tuning if recall < 98%
