# Research Report: Gradient Boosting (XGBoost & LightGBM) for Earthquake Classification

**Research Date:** 2026-01-02
**Context:** Binary classification (Shallow 0-70km vs Non-Shallow >70km), 2.9M records, Features: Lat/Long/Magnitude

## Executive Summary

Gradient Boosting algorithms (XGBoost, LightGBM) are top-tier choices for earthquake depth classification, offering state-of-the-art performance through sequential ensemble learning. **LightGBM recommended over XGBoost** for 2.9M records due to superior speed and memory efficiency. Both excel at recall optimization through scale_pos_weight, custom objectives, and threshold tuning.

Key advantages: highest accuracy potential, efficient handling of large datasets, built-in regularization, GPU support, extensive hyperparameter control for recall maximization.

**Recommendation:** Implement **LightGBM** as primary gradient boosting algorithm.

## Key Findings

### 1. Algorithm Overview

**Gradient Boosting = Sequential Ensemble Learning**

- Trains trees sequentially, each correcting errors of previous trees
- Builds additive model: F(x) = f₁(x) + f₂(x) + ... + fₙ(x)
- Uses gradient descent to minimize loss function
- **Boosting vs Bagging:** Boosting builds dependent trees sequentially; Bagging (RF) builds independent trees in parallel

**XGBoost vs LightGBM:**

| Feature | XGBoost | LightGBM |
|---------|---------|----------|
| **Algorithm** | Level-wise tree growth | Leaf-wise tree growth |
| **Speed (2.9M records)** | Moderate | **Very Fast** (3-5x faster) |
| **Memory Usage** | Higher | **Lower** (uses histogram binning) |
| **Accuracy** | Excellent | **Excellent** (often better) |
| **Large Dataset Handling** | Good | **Excellent** |
| **GPU Support** | Yes | Yes (faster) |
| **Categorical Features** | Manual encoding | Native support |
| **Overfitting Risk** | Lower | Slightly higher (leaf-wise growth) |
| **Recommended For** | Stability, smaller datasets | **Large datasets (2.9M), speed** |

**Winner for 2.9M records:** **LightGBM** (faster training, lower memory, excellent performance)

### 2. Why Gradient Boosting Complements Existing Models

| Aspect | KNN | Decision Tree | Random Forest | **Gradient Boosting** |
|--------|-----|--------------|---------------|---------------------|
| Learning | Instance-based | Single tree | Bagging ensemble | **Boosting ensemble** |
| Error Correction | None | None | Averaging | **Sequential correction** |
| Complexity | Simple boundaries | Axis-aligned | Multiple boundaries | **Complex non-linear** |
| Overfitting | Low | High | Low | **Medium (with regularization)** |
| Performance | Good | Moderate | Very Good | **Excellent** |
| Training | Fast | Very fast | Moderate | Moderate-Slow |
| Recall Optimization | Threshold only | class_weight | class_weight | **scale_pos_weight + custom loss** |

**Complementary Value:**
- KNN: Captures local patterns
- RF: Robust ensemble averaging
- **Gradient Boosting:** Iteratively corrects misclassifications → highest potential recall

### 3. LightGBM for Large Datasets (2.9M Records)

**Advantages:**

1. **Histogram-Based Learning:**
   - Bins continuous features into discrete buckets
   - Reduces memory from O(#data × #features) to O(#bins × #features)
   - Faster split finding: O(#bins) vs O(#data)

2. **Leaf-Wise Growth:**
   - Grows tree by splitting leaf with max loss reduction (vs level-wise)
   - Deeper, more accurate trees with fewer nodes
   - Faster convergence

3. **Parallel & GPU Support:**
   - Multi-threaded training
   - GPU acceleration for massive speedup
   - Distributed training for datasets > memory

4. **Memory Efficiency:**
   - ~3-5x less memory than XGBoost
   - Important for 2.9M records

**Expected Performance (2.9M records):**
- Training time: 5-15 minutes (CPU), 1-3 minutes (GPU)
- Memory: 1-3 GB
- Accuracy: 97-99%
- Recall: 97-99%+ (with tuning)

### 4. Recall Optimization Techniques

**Priority:** Maximize recall for Shallow class (minimize false negatives)

#### Method 1: Scale Positive Weight

```python
import lightgbm as lgb

# Calculate class imbalance ratio
n_negative = (y_train == 0).sum()  # Non-Shallow
n_positive = (y_train == 1).sum()  # Shallow
scale_pos_weight = n_negative / n_positive

lgb_model = lgb.LGBMClassifier(
    scale_pos_weight=scale_pos_weight,  # Penalize shallow misclassification
    # For even higher recall, increase further:
    # scale_pos_weight=scale_pos_weight * 2
)
```

#### Method 2: Class Weights

```python
# Alternative to scale_pos_weight
lgb_model = lgb.LGBMClassifier(
    class_weight='balanced',
    # or manually: class_weight={0: 1, 1: 5}
)
```

#### Method 3: Custom Loss Function (Advanced)

```python
import numpy as np

def focal_loss_objective(y_true, y_pred):
    """
    Focal Loss: focuses on hard-to-classify examples
    Reduces weight on easy examples, increases on hard examples
    """
    gamma = 2.0  # Focusing parameter
    alpha = 0.25  # Class balance

    p = 1 / (1 + np.exp(-y_pred))  # Sigmoid

    # Gradient
    grad = alpha * (y_true - p) * (1 - p) ** gamma

    # Hessian
    hess = alpha * p * (1 - p) * ((1 - p) ** gamma - gamma * (y_true - p) * (1 - p) ** (gamma - 1))

    return grad, hess

lgb_model = lgb.train(
    params,
    train_set,
    fobj=focal_loss_objective  # Custom objective for recall
)
```

#### Method 4: Threshold Tuning

```python
# Train with scale_pos_weight
lgb_model.fit(X_train, y_train)

# Predict probabilities
y_proba = lgb_model.predict_proba(X_test)[:, 1]

# Lower threshold to increase recall
threshold = 0.3  # Default is 0.5
y_pred_tuned = (y_proba >= threshold).astype(int)

# Find optimal threshold for target recall
from sklearn.metrics import precision_recall_curve
precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
target_recall = 0.99
threshold_idx = np.argmax(recall >= target_recall)
optimal_threshold = thresholds[threshold_idx]
```

#### Method 5: Early Stopping with Recall Metric

```python
from sklearn.metrics import make_scorer, recall_score

lgb_model = lgb.LGBMClassifier(
    n_estimators=1000,
    early_stopping_rounds=50,
)

lgb_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric='binary_logloss',  # or custom recall metric
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]
)
```

### 5. Hyperparameter Tuning Strategy

**Key Hyperparameters for Recall:**

```python
import lightgbm as lgb
from sklearn.model_selection import GridSearchCV

# Baseline parameters
baseline_params = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',  # Gradient Boosting Decision Tree
    'verbosity': 1,
    'n_jobs': -1,
    'random_state': 42,
}

# Tuning grid
param_grid = {
    # Number of boosting iterations
    'n_estimators': [100, 200, 300, 500],

    # Learning rate (lower = more trees needed, better generalization)
    'learning_rate': [0.01, 0.05, 0.1, 0.2],

    # Max depth of trees
    'max_depth': [10, 20, 30, -1],  # -1 = no limit

    # Number of leaves (leaf-wise growth)
    'num_leaves': [31, 63, 127, 255],  # Must be < 2^max_depth

    # Min data per leaf (prevent overfitting)
    'min_child_samples': [20, 50, 100, 200],

    # Feature fraction (randomly select features per tree)
    'feature_fraction': [0.6, 0.8, 1.0],

    # Bagging fraction (randomly select data per tree)
    'bagging_fraction': [0.6, 0.8, 1.0],
    'bagging_freq': [5],

    # Regularization
    'reg_alpha': [0, 0.1, 0.5, 1.0],  # L1 regularization
    'reg_lambda': [0, 0.1, 0.5, 1.0],  # L2 regularization

    # Class imbalance
    'scale_pos_weight': [1, 2, 3, 5],  # Adjust based on class ratio
}

# Grid search with recall scoring
lgb_grid = GridSearchCV(
    lgb.LGBMClassifier(**baseline_params),
    param_grid,
    scoring='recall',  # Optimize for Shallow class recall
    cv=3,  # 3-fold CV (faster for large dataset)
    verbose=2,
    n_jobs=-1
)

lgb_grid.fit(X_train, y_train)
print(f"Best parameters: {lgb_grid.best_params_}")
print(f"Best recall: {lgb_grid.best_score_:.4f}")
```

**Recommended Starting Point (LightGBM):**

```python
lgb_baseline = lgb.LGBMClassifier(
    objective='binary',
    metric='binary_logloss',
    boosting_type='gbdt',

    # Tree structure
    n_estimators=300,           # Boosting iterations
    learning_rate=0.05,         # Moderate learning rate
    max_depth=20,               # Prevent overfitting
    num_leaves=63,              # 2^6 - 1 leaves

    # Sampling
    min_child_samples=100,      # Min samples per leaf
    feature_fraction=0.8,       # Use 80% features per tree
    bagging_fraction=0.8,       # Use 80% data per tree
    bagging_freq=5,             # Bagging every 5 iterations

    # Regularization
    reg_alpha=0.1,              # L1 regularization
    reg_lambda=0.1,             # L2 regularization

    # Class imbalance (calculate from data)
    scale_pos_weight=2.0,       # Adjust based on class ratio

    # Performance
    n_jobs=-1,
    random_state=42,
    verbose=1
)
```

### 6. Implementation Best Practices

**Full Pipeline (LightGBM):**

```python
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, classification_report, roc_auc_score

# 1. Load data (already done)
# X = df[['Latitude', 'Longitude', 'Magnitude']].values
# y = (df['Depth'] <= 70).astype(int)

# 2. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Calculate scale_pos_weight
n_negative = (y_train == 0).sum()
n_positive = (y_train == 1).sum()
scale_pos_weight = n_negative / n_positive
print(f"Class imbalance ratio: {scale_pos_weight:.2f}")

# 4. Train LightGBM (NO SCALING NEEDED - tree-based)
lgb_model = lgb.LGBMClassifier(
    objective='binary',
    metric='binary_logloss',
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
    verbose=1
)

print("Training LightGBM...")
lgb_model.fit(X_train, y_train)

# 5. Predict
y_pred_lgb = lgb_model.predict(X_test)
y_proba_lgb = lgb_model.predict_proba(X_test)[:, 1]

# 6. Evaluate
lgb_recall = recall_score(y_test, y_pred_lgb, pos_label=1)
lgb_auc = roc_auc_score(y_test, y_proba_lgb)

print(f"\nLightGBM Results:")
print(f"  Recall (Shallow): {lgb_recall:.4f}")
print(f"  ROC-AUC: {lgb_auc:.4f}")
print(classification_report(y_test, y_pred_lgb, target_names=['Non-Shallow', 'Shallow']))

# 7. Feature Importance
feature_names = ['Latitude', 'Longitude', 'Magnitude']
importances = lgb_model.feature_importances_
print("\nFeature Importances:")
for name, imp in zip(feature_names, importances):
    print(f"  {name}: {imp}")

# 8. Optional: Threshold Tuning
threshold = 0.3
y_pred_tuned = (y_proba_lgb >= threshold).astype(int)
tuned_recall = recall_score(y_test, y_pred_tuned, pos_label=1)
print(f"\nTuned Recall (threshold={threshold}): {tuned_recall:.4f}")
```

**GPU Acceleration (Optional):**

```python
# Install: pip install lightgbm --install-option=--gpu

lgb_gpu = lgb.LGBMClassifier(
    device='gpu',  # Use GPU
    gpu_platform_id=0,
    gpu_device_id=0,
    # ... other parameters same as above
)
```

### 7. XGBoost Implementation (Alternative)

```python
import xgboost as xgb

# Calculate scale_pos_weight
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

xgb_model = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',

    # Tree structure
    n_estimators=300,
    learning_rate=0.05,
    max_depth=10,  # XGBoost uses depth, not leaves

    # Sampling
    min_child_weight=50,
    subsample=0.8,
    colsample_bytree=0.8,

    # Regularization
    reg_alpha=0.1,
    reg_lambda=0.1,

    # Class imbalance
    scale_pos_weight=scale_pos_weight,

    # Performance
    n_jobs=-1,
    random_state=42,
    verbosity=1
)

xgb_model.fit(X_train, y_train)
```

## Comparative Analysis

### LightGBM vs XGBoost vs Random Forest

| Metric | LightGBM | XGBoost | Random Forest |
|--------|----------|---------|---------------|
| **Training Speed (2.9M)** | ⭐⭐⭐ (5-15 min) | ⭐⭐ (15-30 min) | ⭐⭐ (10-20 min) |
| **Memory Usage** | ⭐⭐⭐ (1-3 GB) | ⭐⭐ (3-5 GB) | ⭐⭐ (2-4 GB) |
| **Accuracy Potential** | ⭐⭐⭐ (98-99%) | ⭐⭐⭐ (98-99%) | ⭐⭐ (96-97%) |
| **Recall Optimization** | ⭐⭐⭐ (scale_pos_weight + custom loss) | ⭐⭐⭐ (scale_pos_weight) | ⭐⭐ (class_weight) |
| **Overfitting Risk** | ⭐⭐ (leaf-wise) | ⭐ (level-wise) | ⭐ (bagging) |
| **Interpretability** | ⭐⭐ | ⭐⭐ | ⭐⭐⭐ |
| **Hyperparameter Complexity** | ⭐⭐ (many params) | ⭐⭐ (many params) | ⭐ (fewer params) |

**Recommendation:** Use **LightGBM** for best balance of speed, memory, and accuracy.

### Boosting vs Bagging (RF)

**When to use Gradient Boosting:**
- Need highest possible accuracy/recall
- Willing to invest time in hyperparameter tuning
- Have computational resources (CPU/GPU)
- Dataset is clean (boosting sensitive to noise)

**When to use Random Forest:**
- Need quick baseline with minimal tuning
- Data has high noise/outliers
- Want simplicity and interpretability
- Need very fast training

## Implementation Recommendations

### Integration with Existing Code

**Add to `earthquake_classification.py`:**

```python
# After Random Forest section, add:

# Step 9: Train and evaluate LightGBM model
print("\n[9/10] Training LightGBM Classifier...")
import lightgbm as lgb

# Calculate class imbalance
n_negative = (y_train == 0).sum()
n_positive = (y_train == 1).sum()
scale_pos_weight = n_negative / n_positive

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
    verbose=-1  # Suppress training output
)

# LightGBM does NOT need scaling
lgb_model.fit(X_train, y_train)
print("✓ LightGBM model trained")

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

# Update comparison
comparison_df = pd.DataFrame({
    'Model': ['KNN', 'Decision Tree', 'Random Forest', 'LightGBM'],
    'Accuracy': [knn_accuracy, dt_accuracy, rf_accuracy, lgb_accuracy],
    'Recall (Shallow)': [knn_recall_shallow, dt_recall_shallow, rf_recall_shallow, lgb_recall_shallow],
    'Precision (Shallow)': [knn_precision_shallow, dt_precision_shallow, rf_precision_shallow, lgb_precision_shallow],
    'F1-Score (Shallow)': [knn_f1_shallow, dt_f1_shallow, rf_f1_shallow, lgb_f1_shallow]
})
```

## Common Pitfalls

1. **Overfitting with leaf-wise growth:** LightGBM's leaf-wise growth can overfit if `num_leaves` too high or `min_child_samples` too low
2. **Ignoring scale_pos_weight:** Essential for imbalanced classification
3. **Too high learning_rate:** Use 0.01-0.1 range; lower = better generalization
4. **Not using early_stopping:** Prevents overfitting and saves time
5. **Unnecessary scaling:** Tree-based models don't need StandardScaler
6. **num_leaves > 2^max_depth:** LightGBM will throw warning

## Expected Results for Earthquake Dataset

**Predictions (LightGBM):**
- **Accuracy:** 97-99% (highest among all models)
- **Recall (Shallow):** 97-99%+ (competitive with or exceeding KNN's 98.5%)
- **Precision (Shallow):** 96-98%
- **F1-Score:** 97-99%
- **Training Time:** 5-15 minutes (CPU), 1-3 minutes (GPU)

**Feature Importance (likely):**
1. Latitude (highest)
2. Longitude
3. Magnitude (lowest)

## Conclusion

LightGBM is **HIGHLY RECOMMENDED** as the second algorithm because:

1. ✅ State-of-the-art accuracy and recall potential (98-99%)
2. ✅ Efficient handling of 2.9M records (3-5x faster than XGBoost)
3. ✅ Superior recall optimization: scale_pos_weight + custom loss functions
4. ✅ Complements RF (boosting vs bagging) and KNN (sequential vs instance-based)
5. ✅ Memory efficient (histogram-based learning)
6. ✅ GPU support for massive speedup
7. ✅ Extensive hyperparameter control for fine-tuning
8. ✅ Expected to match or exceed KNN's 98.5% recall

**Next Steps:**
1. Implement LightGBM in earthquake_classification.py
2. Tune scale_pos_weight for optimal recall
3. Compare with KNN, DT, RF on same test set
4. Consider threshold tuning if recall < 98.5%
5. Optional: Try GPU acceleration if available
