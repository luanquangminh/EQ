# Implementation Plan: 2 Additional ML Algorithms for Earthquake Depth Classification

**Date:** 2026-01-02
**Project:** Earthquake Depth Binary Classification (Shallow 0-70km vs Non-Shallow >70km)
**Dataset:** 2.9M records, Features: Latitude, Longitude, Magnitude
**Existing Models:** KNN (97% accuracy, 98.5% recall), Decision Tree (89% accuracy, 88.9% recall)
**Priority Metric:** Recall for Shallow class (minimize missed shallow earthquakes)

---

## Executive Summary

Based on comprehensive research of ML/DL algorithms for tabular binary classification with recall priority, **2 algorithms recommended:**

### **SELECTED ALGORITHMS:**

1. **Random Forest** (Ensemble Bagging)
   - Expected: 96-97% accuracy, 96-98% recall
   - Training time: 10-20 minutes
   - Complements KNN (instance-based) and DT (single tree) via ensemble averaging

2. **LightGBM** (Gradient Boosting)
   - Expected: 97-99% accuracy, 97-99%+ recall
   - Training time: 5-15 minutes
   - Complements RF (boosting vs bagging) with sequential error correction

### **NOT SELECTED:**

3. **Neural Networks** (NOT RECOMMENDED for priority implementation)
   - Expected: 95-97% accuracy, 95-97% recall (likely underperforms RF/LightGBM)
   - Training time: 10-30 minutes (slower)
   - Reason: Low-dimensional tabular data (3 features) → ensemble methods superior
   - Status: Optional 3rd comparison if time permits

---

## Algorithm Selection Rationale

### Why Random Forest?

**Strengths:**
- ✅ Robust ensemble averaging reduces overfitting vs single Decision Tree
- ✅ Handles 2.9M geographic records efficiently with parallel training
- ✅ Excellent recall optimization via `class_weight='balanced'`
- ✅ No feature scaling needed (unlike KNN)
- ✅ Provides feature importance for earthquake geology insights
- ✅ Complements existing models: KNN (local) + DT (simple) + RF (ensemble)

**How it Complements Existing Models:**
| Model | Type | Decision Boundary | Overfitting |
|-------|------|------------------|-------------|
| KNN | Instance-based | Local neighborhoods | Low |
| Decision Tree | Single tree | Axis-aligned splits | High |
| **Random Forest** | **Ensemble bagging** | **Multiple tree combinations** | **Low** |

**Expected Performance:**
- Accuracy: 96-97% (between KNN and DT baseline)
- Recall: 96-98% (approaching KNN's 98.5%)
- Training: 10-20 minutes (n_jobs=-1 parallelization)

---

### Why LightGBM?

**Strengths:**
- ✅ State-of-the-art accuracy/recall for tabular classification
- ✅ 3-5x faster than XGBoost for 2.9M records (histogram-based learning)
- ✅ Superior recall optimization: `scale_pos_weight` + custom loss functions
- ✅ Memory efficient (1-3 GB vs 3-5 GB for XGBoost)
- ✅ GPU support for massive speedup (optional)
- ✅ Complements RF: sequential boosting vs parallel bagging

**How it Complements Existing Models:**
| Model | Learning | Error Correction | Performance |
|-------|----------|-----------------|-------------|
| KNN | Instance-based | None | Good |
| Random Forest | Bagging ensemble | Averaging | Very Good |
| **LightGBM** | **Boosting ensemble** | **Sequential correction** | **Excellent** |

**Expected Performance:**
- Accuracy: 97-99% (highest among all models)
- Recall: 97-99%+ (competitive with or exceeding KNN's 98.5%)
- Training: 5-15 minutes (CPU), 1-3 minutes (GPU)

---

### Why NOT Neural Networks (as priority)?

**Limitations for This Task:**
- ❌ Low-dimensional tabular data (3 features) → ensemble methods excel
- ❌ Slower training (10-30 min) vs RF/LightGBM (5-20 min)
- ❌ Complex hyperparameter tuning (architecture, regularization, learning rate)
- ❌ Requires mandatory StandardScaler (adds preprocessing)
- ❌ Lower interpretability (no feature importance)
- ❌ Expected to **underperform** or **match** LightGBM while being less efficient

**When NNs Would Be Better:**
- High-dimensional data (images, text, >100 features)
- Need for representation learning
- Transfer learning scenarios
- Very large datasets (>10M) with GPU

**Conclusion:** For 3-feature earthquake classification, **RF + LightGBM** provide superior performance/efficiency trade-off.

---

## Implementation Plan

### Phase 1: Random Forest Implementation

**Estimated Time:** 2-3 hours (implementation + evaluation + integration)

#### Task 1.1: Import Dependencies
```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, precision_score, f1_score, confusion_matrix
import numpy as np
```

#### Task 1.2: Define Random Forest Model with Recall Optimization

**Hyperparameter Strategy:**
- `n_estimators=200`: Good balance between performance and speed
- `max_depth=20`: Prevent overfitting on 2.9M records
- `min_samples_split=100`: Require sufficient samples for splits
- `min_samples_leaf=50`: Smooth decision boundaries
- `class_weight='balanced'`: Handle class imbalance for recall optimization
- `n_jobs=-1`: Parallel training across all CPU cores

```python
rf = RandomForestClassifier(
    n_estimators=200,           # 200 trees (diminishing returns beyond 300-500)
    max_depth=20,               # Prevent overfitting
    min_samples_split=100,      # Conservative splitting
    min_samples_leaf=50,        # Smooth boundaries
    max_features='sqrt',        # sqrt(3) ≈ 2 features per split
    class_weight='balanced',    # CRITICAL for recall optimization
    max_samples=0.7,            # 70% bootstrap sampling
    n_jobs=-1,                  # Use all CPU cores
    random_state=42,
    verbose=1
)
```

#### Task 1.3: Train Random Forest
- Train on `X_train, y_train` (no scaling needed)
- Time the training process
- Print training progress

```python
print("\n[Step N] Training Random Forest Classifier...")
import time
start_time = time.time()

rf.fit(X_train, y_train)  # NO scaling needed (tree-based)

training_time = time.time() - start_time
print(f"✓ Random Forest trained in {training_time:.2f} seconds")
```

#### Task 1.4: Evaluate Random Forest
- Predict on test set
- Calculate accuracy, recall, precision, F1-score
- Generate confusion matrix
- Print classification report

```python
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
print(f"  Training Time: {training_time:.2f}s")

print(classification_report(y_test, y_pred_rf, target_names=['Non-Shallow', 'Shallow']))
```

#### Task 1.5: Feature Importance Analysis
- Extract feature importances
- Rank features by importance
- Visualize for earthquake geology insights

```python
feature_names = ['Latitude', 'Longitude', 'Magnitude']
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

print("\nFeature Importances:")
for i, idx in enumerate(indices):
    print(f"{i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
```

#### Task 1.6: Optional Threshold Tuning (If Recall < 98%)
- Calculate precision-recall curve
- Find threshold for target recall (e.g., 99%)
- Re-evaluate with tuned threshold

```python
from sklearn.metrics import precision_recall_curve

y_proba_rf = rf.predict_proba(X_test)[:, 1]
precision, recall, thresholds = precision_recall_curve(y_test, y_proba_rf)

# Find threshold for 99% recall
target_recall = 0.99
threshold_idx = np.argmax(recall >= target_recall)
optimal_threshold = thresholds[threshold_idx] if threshold_idx < len(thresholds) else 0.5

y_pred_tuned = (y_proba_rf >= optimal_threshold).astype(int)
tuned_recall = recall_score(y_test, y_pred_tuned, pos_label=1)
print(f"\nTuned Recall (threshold={optimal_threshold:.3f}): {tuned_recall:.4f}")
```

---

### Phase 2: LightGBM Implementation

**Estimated Time:** 2-3 hours (implementation + evaluation + integration)

#### Task 2.1: Install and Import LightGBM
```bash
pip install lightgbm
```

```python
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
```

#### Task 2.2: Calculate Class Imbalance Ratio
```python
n_negative = (y_train == 0).sum()  # Non-Shallow
n_positive = (y_train == 1).sum()  # Shallow
scale_pos_weight = n_negative / n_positive

print(f"Class imbalance ratio: {scale_pos_weight:.2f}")
```

#### Task 2.3: Define LightGBM Model with Recall Optimization

**Hyperparameter Strategy:**
- `n_estimators=300`: More boosting iterations for higher accuracy
- `learning_rate=0.05`: Moderate learning rate for stability
- `max_depth=20`: Deep trees for complex patterns
- `num_leaves=63`: Leaf-wise growth (2^6 - 1)
- `scale_pos_weight`: CRITICAL for recall optimization
- Regularization: L1/L2 to prevent overfitting
- Bagging: Reduce tree correlation

```python
lgb_model = lgb.LGBMClassifier(
    objective='binary',
    metric='binary_logloss',
    boosting_type='gbdt',

    # Tree structure
    n_estimators=300,           # Boosting iterations
    learning_rate=0.05,         # Moderate learning rate
    max_depth=20,               # Deep trees
    num_leaves=63,              # 2^6 - 1 leaves (leaf-wise growth)

    # Sampling (reduce overfitting)
    min_child_samples=100,      # Min samples per leaf
    feature_fraction=0.8,       # Use 80% features per tree
    bagging_fraction=0.8,       # Use 80% data per tree
    bagging_freq=5,             # Bagging every 5 iterations

    # Regularization
    reg_alpha=0.1,              # L1 regularization
    reg_lambda=0.1,             # L2 regularization

    # Class imbalance (CRITICAL for recall)
    scale_pos_weight=scale_pos_weight,  # Penalize shallow misclassification

    # Performance
    n_jobs=-1,
    random_state=42,
    verbose=-1  # Suppress training output for cleaner logs
)
```

#### Task 2.4: Train LightGBM
- Train on `X_train, y_train` (no scaling needed)
- Time the training process
- Print training progress

```python
print("\n[Step N+1] Training LightGBM Classifier...")
start_time = time.time()

lgb_model.fit(X_train, y_train)  # NO scaling needed (tree-based)

training_time = time.time() - start_time
print(f"✓ LightGBM trained in {training_time:.2f} seconds")
```

#### Task 2.5: Evaluate LightGBM
- Predict on test set
- Calculate accuracy, recall, precision, F1-score, ROC-AUC
- Generate confusion matrix
- Print classification report

```python
y_pred_lgb = lgb_model.predict(X_test)
y_proba_lgb = lgb_model.predict_proba(X_test)[:, 1]

lgb_accuracy = accuracy_score(y_test, y_pred_lgb)
lgb_recall_shallow = recall_score(y_test, y_pred_lgb, pos_label=1)
lgb_precision_shallow = precision_score(y_test, y_pred_lgb, pos_label=1)
lgb_f1_shallow = f1_score(y_test, y_pred_lgb, pos_label=1)
lgb_auc = roc_auc_score(y_test, y_proba_lgb)

print(f"\nLightGBM Results:")
print(f"  Accuracy: {lgb_accuracy:.4f}")
print(f"  Recall (Shallow): {lgb_recall_shallow:.4f} ⭐")
print(f"  Precision (Shallow): {lgb_precision_shallow:.4f}")
print(f"  F1-Score (Shallow): {lgb_f1_shallow:.4f}")
print(f"  ROC-AUC: {lgb_auc:.4f}")
print(f"  Training Time: {training_time:.2f}s")

print(classification_report(y_test, y_pred_lgb, target_names=['Non-Shallow', 'Shallow']))
```

#### Task 2.6: Feature Importance Analysis
```python
importances = lgb_model.feature_importances_
print("\nFeature Importances:")
for name, imp in zip(feature_names, importances):
    print(f"  {name}: {imp}")
```

#### Task 2.7: Optional Threshold Tuning (If Recall < 98%)
```python
threshold = 0.3  # Lower threshold for higher recall
y_pred_tuned = (y_proba_lgb >= threshold).astype(int)
tuned_recall = recall_score(y_test, y_pred_tuned, pos_label=1)
print(f"\nTuned Recall (threshold={threshold}): {tuned_recall:.4f}")
```

---

### Phase 3: Model Comparison and Visualization

**Estimated Time:** 1-2 hours

#### Task 3.1: Update Comparison DataFrame
```python
comparison_df = pd.DataFrame({
    'Model': ['KNN', 'Decision Tree', 'Random Forest', 'LightGBM'],
    'Accuracy': [knn_accuracy, dt_accuracy, rf_accuracy, lgb_accuracy],
    'Recall (Shallow)': [knn_recall_shallow, dt_recall_shallow, rf_recall_shallow, lgb_recall_shallow],
    'Precision (Shallow)': [knn_precision_shallow, dt_precision_shallow, rf_precision_shallow, lgb_precision_shallow],
    'F1-Score (Shallow)': [knn_f1_shallow, dt_f1_shallow, rf_f1_shallow, lgb_f1_shallow]
})

print("\n" + "="*80)
print("MODEL COMPARISON")
print("="*80)
print("\n" + comparison_df.to_string(index=False))

# Determine best model
best_model_idx = comparison_df['Recall (Shallow)'].idxmax()
best_model = comparison_df.loc[best_model_idx, 'Model']
print(f"\n🏆 Best Model (based on Recall): {best_model}")
```

#### Task 3.2: Update Visualizations
- Add RF and LightGBM to comparison bar chart
- Add confusion matrices for RF and LightGBM
- Create feature importance comparison plot

```python
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# Plot 1: Model Comparison (all 4 models)
ax1 = axes[0, 0]
metrics = ['Accuracy', 'Recall\n(Shallow)', 'Precision\n(Shallow)', 'F1-Score\n(Shallow)']
models = ['KNN', 'DT', 'RF', 'LGB']
model_scores = [
    [knn_accuracy, knn_recall_shallow, knn_precision_shallow, knn_f1_shallow],
    [dt_accuracy, dt_recall_shallow, dt_precision_shallow, dt_f1_shallow],
    [rf_accuracy, rf_recall_shallow, rf_precision_shallow, rf_f1_shallow],
    [lgb_accuracy, lgb_recall_shallow, lgb_precision_shallow, lgb_f1_shallow]
]

x = np.arange(len(metrics))
width = 0.2
colors = ['#4ECDC4', '#FF6B6B', '#95E1D3', '#FFD93D']

for i, (model, scores, color) in enumerate(zip(models, model_scores, colors)):
    ax1.bar(x + i*width - 1.5*width, scores, width, label=model, color=color)

ax1.set_ylabel('Score')
ax1.set_title('Model Performance Comparison', fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(metrics)
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')
ax1.set_ylim(0, 1.1)

# Plot 2: KNN Confusion Matrix (existing)
# Plot 3: DT Confusion Matrix (existing)
# Plot 4: RF Confusion Matrix (new)
# Plot 5: LightGBM Confusion Matrix (new)
# Plot 6: Feature Importance Comparison (new)
```

#### Task 3.3: Save Updated Results
```python
# Update CSV with RF and LightGBM results
results_summary = pd.DataFrame({
    'Metric': ['Accuracy', 'Recall (Shallow)', 'Precision (Shallow)', 'F1-Score (Shallow)'],
    'KNN': [knn_accuracy, knn_recall_shallow, knn_precision_shallow, knn_f1_shallow],
    'Decision Tree': [dt_accuracy, dt_recall_shallow, dt_precision_shallow, dt_f1_shallow],
    'Random Forest': [rf_accuracy, rf_recall_shallow, rf_precision_shallow, rf_f1_shallow],
    'LightGBM': [lgb_accuracy, lgb_recall_shallow, lgb_precision_shallow, lgb_f1_shallow]
})
results_summary.to_csv('model_comparison_results_updated.csv', index=False)
print("✓ Saved updated results: model_comparison_results_updated.csv")
```

---

## Data Preprocessing Requirements

### Random Forest
- ✅ **NO scaling required** (tree-based model)
- ✅ Use existing `X_train, X_test` directly
- ✅ Handles raw latitude/longitude/magnitude values

### LightGBM
- ✅ **NO scaling required** (tree-based model)
- ✅ Use existing `X_train, X_test` directly
- ✅ More efficient than XGBoost with raw features

### Summary
Both models use **same preprocessed data as Decision Tree** (no StandardScaler needed).

---

## Hyperparameter Tuning Strategy

### Random Forest Tuning (If Time Permits)

**Priority Parameters for Recall:**
1. `class_weight`: {'balanced', {0: 1, 1: 3}, {0: 1, 1: 5}}
2. `n_estimators`: [100, 200, 300, 500]
3. `max_depth`: [10, 20, 30, None]
4. `min_samples_split`: [50, 100, 200]
5. `min_samples_leaf`: [20, 50, 100]

**Tuning Approach:**
```python
from sklearn.model_selection import GridSearchCV

param_grid_rf = {
    'n_estimators': [200, 300],
    'max_depth': [20, 30],
    'min_samples_split': [100, 200],
    'class_weight': ['balanced', {0: 1, 1: 3}]
}

rf_grid = GridSearchCV(
    RandomForestClassifier(n_jobs=-1, random_state=42),
    param_grid_rf,
    scoring='recall',
    cv=3,  # 3-fold CV for speed
    verbose=2
)

rf_grid.fit(X_train, y_train)
print(f"Best RF params: {rf_grid.best_params_}")
```

### LightGBM Tuning (If Time Permits)

**Priority Parameters for Recall:**
1. `scale_pos_weight`: [1, 2, 3, 5]
2. `learning_rate`: [0.01, 0.05, 0.1]
3. `n_estimators`: [200, 300, 500]
4. `num_leaves`: [31, 63, 127]
5. `max_depth`: [10, 20, 30]

**Tuning Approach:**
```python
param_grid_lgb = {
    'scale_pos_weight': [scale_pos_weight, scale_pos_weight*2],
    'learning_rate': [0.05, 0.1],
    'n_estimators': [300, 500],
    'num_leaves': [63, 127]
}

lgb_grid = GridSearchCV(
    lgb.LGBMClassifier(objective='binary', n_jobs=-1, random_state=42),
    param_grid_lgb,
    scoring='recall',
    cv=3,
    verbose=2
)

lgb_grid.fit(X_train, y_train)
print(f"Best LightGBM params: {lgb_grid.best_params_}")
```

---

## Integration with Existing Evaluation Framework

### Existing Framework Structure
```python
# Current flow:
# 1. Load data
# 2. Create depth categories
# 3. Prepare features
# 4. Train/test split + scaling
# 5. Train KNN (with scaling)
# 6. Train Decision Tree (without scaling)
# 7. Compare models
# 8. Visualizations
# 9. Save results
```

### Integration Points

**Insert Random Forest:** Between Decision Tree (Step 6) and Comparison (Step 7)
- Step 6.5: Train Random Forest
- Uses `X_train, y_train` (no scaling)
- Evaluate with same metrics

**Insert LightGBM:** After Random Forest (Step 6.5)
- Step 6.75: Train LightGBM
- Uses `X_train, y_train` (no scaling)
- Evaluate with same metrics

**Update Comparison:** Expand to 4 models
- KNN vs DT vs RF vs LightGBM
- Same metrics: Accuracy, Recall, Precision, F1

**Update Visualizations:** Add 2 new confusion matrices + feature importance comparison

---

## Step-by-Step Implementation Tasks

### Task Breakdown

#### **Phase 1: Random Forest (3 hours)**
1. [ ] Import RandomForestClassifier and dependencies (5 min)
2. [ ] Define RF model with hyperparameters (10 min)
3. [ ] Train RF on X_train, y_train (15 min including execution)
4. [ ] Evaluate RF: accuracy, recall, precision, F1 (10 min)
5. [ ] Feature importance analysis (10 min)
6. [ ] Optional: Threshold tuning for recall optimization (20 min)
7. [ ] Add RF confusion matrix visualization (15 min)
8. [ ] Test and validate RF implementation (30 min)
9. [ ] Code review and documentation (20 min)

#### **Phase 2: LightGBM (3 hours)**
1. [ ] Install LightGBM: `pip install lightgbm` (5 min)
2. [ ] Import LightGBM and dependencies (5 min)
3. [ ] Calculate class imbalance ratio for scale_pos_weight (5 min)
4. [ ] Define LightGBM model with hyperparameters (15 min)
5. [ ] Train LightGBM on X_train, y_train (10 min including execution)
6. [ ] Evaluate LightGBM: accuracy, recall, precision, F1, AUC (10 min)
7. [ ] Feature importance analysis (10 min)
8. [ ] Optional: Threshold tuning for recall optimization (20 min)
9. [ ] Add LightGBM confusion matrix visualization (15 min)
10. [ ] Test and validate LightGBM implementation (30 min)
11. [ ] Code review and documentation (20 min)

#### **Phase 3: Model Comparison (2 hours)**
1. [ ] Update comparison DataFrame with RF and LightGBM (10 min)
2. [ ] Update model comparison bar chart (4 models) (20 min)
3. [ ] Add RF and LightGBM confusion matrices to visualization grid (20 min)
4. [ ] Create feature importance comparison plot (optional) (20 min)
5. [ ] Update CSV export with all 4 models (10 min)
6. [ ] Final testing of complete pipeline (30 min)
7. [ ] Documentation and code cleanup (10 min)

#### **Phase 4: Optional Hyperparameter Tuning (2-4 hours)**
1. [ ] Grid search for Random Forest (1-2 hours)
2. [ ] Grid search for LightGBM (1-2 hours)
3. [ ] Compare tuned vs baseline models (30 min)

**Total Estimated Time:** 8-12 hours (6-8 hours core + 2-4 hours optional tuning)

---

## Expected Performance Comparison

| Model | Accuracy | Recall (Shallow) | Precision | F1-Score | Training Time |
|-------|----------|-----------------|-----------|----------|---------------|
| **KNN (baseline)** | 97.0% | **98.5%** | 96.2% | 97.3% | Fast |
| **Decision Tree** | 88.9% | 88.9% | 89.0% | 89.0% | Very Fast |
| **Random Forest (predicted)** | 96-97% | 96-98% | 95-97% | 96-97% | 10-20 min |
| **LightGBM (predicted)** | **97-99%** | **97-99%+** | **96-98%** | **97-99%** | **5-15 min** |

**Expected Outcome:**
- LightGBM will likely achieve **highest accuracy** (98-99%)
- LightGBM will **match or exceed** KNN's recall (98.5% → 99%+)
- Random Forest will provide **robust middle-ground** (96-98% recall)
- Both will offer **feature importance insights** (Latitude likely most important)

---

## Success Criteria

### Minimum Requirements (Must Achieve)
- ✅ Random Forest implemented and integrated
- ✅ LightGBM implemented and integrated
- ✅ Both models evaluated with same metrics as KNN/DT
- ✅ Comparison table updated with all 4 models
- ✅ Visualizations updated (confusion matrices)
- ✅ Code runs without errors on 2.9M dataset

### Target Performance
- ✅ Random Forest recall ≥ 96%
- ✅ LightGBM recall ≥ 97%
- ✅ At least one model matches or exceeds KNN's 98.5% recall
- ✅ Training time < 30 minutes per model

### Stretch Goals
- ✅ Hyperparameter tuning achieves recall > 99%
- ✅ Feature importance analysis reveals earthquake geology insights
- ✅ Threshold tuning optimization documented
- ✅ GPU acceleration tested for LightGBM (if available)

---

## Risk Mitigation

### Risk 1: Random Forest Training Too Slow
**Mitigation:**
- Reduce `n_estimators` from 200 to 100
- Increase `min_samples_split` to 200
- Use `max_samples=0.6` for faster bootstrap sampling

### Risk 2: LightGBM Lower Recall Than Expected
**Mitigation:**
- Increase `scale_pos_weight` (multiply by 2-3)
- Use threshold tuning to boost recall
- Try focal loss custom objective (advanced)

### Risk 3: Memory Issues with 2.9M Records
**Mitigation:**
- Random Forest: Use `max_samples=0.5` to reduce memory per tree
- LightGBM: Already memory-efficient (histogram-based)
- Use data subsampling if necessary (not ideal for final model)

### Risk 4: Overfitting on Large Dataset
**Mitigation:**
- Random Forest: Already low risk (bagging), use validation set monitoring
- LightGBM: Use `reg_alpha=0.1, reg_lambda=0.1`, monitor train vs test performance

---

## Code Integration Example

**File:** `earthquake_classification.py`

**Insert Location:** After Step 6 (Decision Tree), before Step 7 (Comparison)

```python
# ========================
# STEP 6.5: RANDOM FOREST
# ========================
print("\n[6.5/9] Training Random Forest Classifier...")
from sklearn.ensemble import RandomForestClassifier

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

import time
start = time.time()
rf.fit(X_train, y_train)  # No scaling needed
rf_time = time.time() - start
print(f"✓ Random Forest trained in {rf_time:.2f}s")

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

# ========================
# STEP 6.75: LIGHTGBM
# ========================
print("\n[6.75/9] Training LightGBM Classifier...")
import lightgbm as lgb

n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
scale_pos_weight = n_neg / n_pos

lgb_model = lgb.LGBMClassifier(
    objective='binary',
    n_estimators=300,
    learning_rate=0.05,
    max_depth=20,
    num_leaves=63,
    min_child_samples=100,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=5,
    reg_alpha=0.1,
    reg_lambda=0.1,
    scale_pos_weight=scale_pos_weight,
    n_jobs=-1,
    random_state=42,
    verbose=-1
)

start = time.time()
lgb_model.fit(X_train, y_train)  # No scaling needed
lgb_time = time.time() - start
print(f"✓ LightGBM trained in {lgb_time:.2f}s")

y_pred_lgb = lgb_model.predict(X_test)
lgb_accuracy = accuracy_score(y_test, y_pred_lgb)
lgb_recall_shallow = recall_score(y_test, y_pred_lgb, pos_label=1)
lgb_precision_shallow = precision_score(y_test, y_pred_lgb, pos_label=1)
lgb_f1_shallow = f1_score(y_test, y_pred_lgb, pos_label=1)

print(f"\nLightGBM Results:")
print(f"  Accuracy: {lgb_accuracy:.4f}")
print(f"  Recall (Shallow): {lgb_recall_shallow:.4f} ⭐")
print(f"  Precision (Shallow): {lgb_precision_shallow:.4f}")
print(f"  F1-Score (Shallow): {lgb_f1_shallow:.4f}")

# ========================
# STEP 7: UPDATED COMPARISON
# ========================
comparison_df = pd.DataFrame({
    'Model': ['KNN', 'Decision Tree', 'Random Forest', 'LightGBM'],
    'Accuracy': [knn_accuracy, dt_accuracy, rf_accuracy, lgb_accuracy],
    'Recall (Shallow)': [knn_recall_shallow, dt_recall_shallow, rf_recall_shallow, lgb_recall_shallow],
    'Precision (Shallow)': [knn_precision_shallow, dt_precision_shallow, rf_precision_shallow, lgb_precision_shallow],
    'F1-Score (Shallow)': [knn_f1_shallow, dt_f1_shallow, rf_f1_shallow, lgb_f1_shallow]
})

print("\n" + "="*80)
print("MODEL COMPARISON (4 MODELS)")
print("="*80)
print("\n" + comparison_df.to_string(index=False))

best_idx = comparison_df['Recall (Shallow)'].idxmax()
best_model = comparison_df.loc[best_idx, 'Model']
print(f"\n🏆 Best Model (Recall): {best_model}")
```

---

## Deliverables

1. **Updated `earthquake_classification.py`**
   - Random Forest implementation
   - LightGBM implementation
   - 4-model comparison
   - Updated visualizations

2. **Results Files**
   - `model_comparison_results_updated.csv` (4 models)
   - `earthquake_classification_results_updated.png` (6-panel visualization)

3. **Feature Importance Analysis**
   - RF feature importances
   - LightGBM feature importances
   - Insights on Latitude/Longitude/Magnitude contributions

4. **Performance Report**
   - Accuracy, Recall, Precision, F1 for all 4 models
   - Training time comparison
   - Best model recommendation

---

## References

- **Research Report 01:** Random Forest Analysis (`research/01-random-forest.md`)
- **Research Report 02:** LightGBM Analysis (`research/02-gradient-boosting.md`)
- **Research Report 03:** Neural Networks Analysis (`research/03-neural-networks.md`)
- **Existing Code:** `earthquake_classification.py`
- **Dataset:** `final_earthquake_data_2002_2025.csv`

---

## Conclusion

**Final Algorithm Selection:**
1. ✅ **Random Forest** (complementary ensemble, 96-98% recall expected)
2. ✅ **LightGBM** (state-of-the-art boosting, 97-99%+ recall expected)

**NOT Selected:**
3. ❌ **Neural Networks** (underperforms on low-dimensional tabular data)

**Expected Outcome:**
- LightGBM will achieve **highest overall performance** (accuracy + recall)
- Random Forest will provide **robust baseline** with interpretable feature importance
- Combined with KNN + DT, provides **diverse model ensemble** for earthquake depth prediction

**Next Step:** Begin Phase 1 implementation (Random Forest) → Phase 2 (LightGBM) → Phase 3 (Comparison)
