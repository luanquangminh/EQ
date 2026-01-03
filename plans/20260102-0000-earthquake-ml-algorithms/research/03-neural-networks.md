# Research Report: Neural Networks for Earthquake Depth Classification

**Research Date:** 2026-01-02
**Context:** Binary classification (Shallow 0-70km vs Non-Shallow >70km), 2.9M records, Features: Lat/Long/Magnitude

## Executive Summary

Neural Networks (NNs) are **NOT RECOMMENDED** as priority for this earthquake classification task. For low-dimensional tabular data (3 features), traditional ML methods (Random Forest, LightGBM) typically outperform NNs in accuracy, training speed, and interpretability. NNs shine with high-dimensional data, complex non-linear patterns, or when feature engineering is automated through deep learning.

**However**, if implementing NN for comparison/learning purposes, use simple feedforward architecture (2-3 hidden layers) with proper regularization to prevent overfitting on 2.9M records.

**Verdict:** Implement **Random Forest + LightGBM** (recommended in research reports 01 & 02). Neural Networks as **optional third comparison** if time permits.

## Key Findings

### 1. Algorithm Overview

**Neural Networks = Layered Non-Linear Function Approximators**

- Input layer: 3 neurons (Latitude, Longitude, Magnitude)
- Hidden layers: Dense (fully connected) layers with non-linear activations
- Output layer: 1 neuron with sigmoid activation (binary classification probability)
- Training: Backpropagation with gradient descent (Adam, SGD)
- Loss: Binary cross-entropy

**Architecture for Tabular Data:**
```
Input (3) → Dense(64, ReLU) → Dropout(0.3) → Dense(32, ReLU) → Dropout(0.3) → Dense(1, Sigmoid)
```

### 2. Neural Networks vs Traditional ML for Tabular Data

**Research Consensus:** For tabular data with few features (<100), **ensemble methods (RF, XGBoost, LightGBM) typically outperform neural networks**.

| Aspect | Neural Networks | Random Forest | LightGBM |
|--------|----------------|---------------|----------|
| **Tabular Data Performance** | Good | **Excellent** | **Excellent** |
| **Few Features (3)** | ⭐⭐ Overkill | ⭐⭐⭐ Ideal | ⭐⭐⭐ Ideal |
| **Training Speed** | Slow (epochs) | Moderate | Fast |
| **Hyperparameter Tuning** | Complex | Simple | Moderate |
| **Interpretability** | Low | High (feature importance) | High |
| **Overfitting Risk** | High (without regularization) | Low | Low-Medium |
| **Scaling Required** | **Yes (mandatory)** | No | No |
| **Recall Optimization** | class_weight + threshold | class_weight + threshold | scale_pos_weight + custom loss |

**When NNs Outperform Ensemble Methods:**
- High-dimensional data (images, text, audio)
- Complex non-linear patterns not captured by trees
- Need for representation learning (feature extraction)
- Transfer learning scenarios
- Very large datasets (>10M records) with GPU acceleration

**For Earthquake Data (3 features, 2.9M records):**
- **NOT** high-dimensional
- Geographic patterns well-handled by tree splits
- No need for representation learning
- → **Ensemble methods more suitable**

### 3. Why Neural Networks Complement Existing Models (If Implemented)

| Aspect | KNN | Decision Tree | Random Forest | LightGBM | **Neural Network** |
|--------|-----|--------------|---------------|----------|------------------|
| Learning Type | Instance-based | Tree splits | Ensemble bagging | Ensemble boosting | **Function approximation** |
| Decision Boundary | Local | Axis-aligned | Multiple axis-aligned | Multiple axis-aligned | **Arbitrary curves** |
| Feature Interactions | Implicit (distance) | Implicit (splits) | Implicit (splits) | Implicit (splits) | **Explicit (weights)** |
| Non-Linearity | High | Medium | High | Very High | **Very High** |

**Complementary Value (Weak):**
- Different learning paradigm (gradient-based vs tree-based vs instance-based)
- Can discover non-axis-aligned patterns (but likely unnecessary for this data)
- Provides diversity in ensemble if combining models

**Reality:** For 3-feature tabular data, NN unlikely to add significant value over RF + LightGBM.

### 4. Overfitting Prevention with 2.9M Records

**Paradox:** Large datasets typically prevent overfitting, **BUT** NNs with too many parameters can still overfit if not regularized.

**Techniques:**

#### 1. Dropout Regularization
```python
from tensorflow.keras import layers

model = Sequential([
    layers.Dense(64, activation='relu', input_shape=(3,)),
    layers.Dropout(0.3),  # Randomly drop 30% of neurons during training
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])
```

#### 2. L1/L2 Regularization
```python
from tensorflow.keras import regularizers

layers.Dense(64, activation='relu',
             kernel_regularizer=regularizers.l2(0.01))  # L2 penalty
```

#### 3. Batch Normalization
```python
layers.Dense(64, activation='relu'),
layers.BatchNormalization(),  # Normalize layer outputs
layers.Dropout(0.3),
```

#### 4. Early Stopping
```python
from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,  # Stop if no improvement for 10 epochs
    restore_best_weights=True
)

model.fit(X_train, y_train, validation_split=0.2, callbacks=[early_stop])
```

#### 5. Simple Architecture
```python
# Avoid deep networks for 3 features
# Good: 2-3 hidden layers, 32-128 neurons
# Bad: 10+ layers, 512+ neurons (overkill)
```

**Recommendation:** Use Dropout (0.2-0.4) + Early Stopping for 2.9M records.

### 5. Recall Optimization in Neural Networks

**Priority:** Maximize recall for Shallow class

#### Method 1: Class Weights

```python
from sklearn.utils.class_weight import compute_class_weight

# Calculate class weights
class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}

# Train with class weights
model.fit(X_train, y_train, class_weight=class_weight_dict)
```

#### Method 2: Focal Loss (Advanced)

```python
import tensorflow.keras.backend as K

def focal_loss(gamma=2.0, alpha=0.25):
    def focal_loss_fixed(y_true, y_pred):
        pt = K.where(K.equal(y_true, 1), y_pred, 1 - y_pred)
        return -K.mean(alpha * K.pow(1 - pt, gamma) * K.log(pt + K.epsilon()))
    return focal_loss_fixed

model.compile(optimizer='adam', loss=focal_loss(gamma=2.0, alpha=0.25))
```

#### Method 3: Threshold Tuning

```python
# Predict probabilities
y_proba = model.predict(X_test)

# Lower threshold to increase recall
threshold = 0.3  # Default is 0.5
y_pred = (y_proba >= threshold).astype(int)
```

#### Method 4: Recall Metric Monitoring

```python
from tensorflow.keras.metrics import Recall

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy', Recall(name='recall')]  # Monitor recall during training
)
```

### 6. Architecture Design for 3-Feature Binary Classification

**Recommended Architecture:**

```python
import tensorflow as tf
from tensorflow.keras import layers, Sequential
from tensorflow.keras.callbacks import EarlyStopping

# Calculate class weights
from sklearn.utils.class_weight import compute_class_weight
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = {i: w for i, w in enumerate(class_weights)}

# Build model
model = Sequential([
    # Input layer (implicit, 3 features)

    # Hidden layer 1
    layers.Dense(64, activation='relu', input_shape=(3,)),
    layers.Dropout(0.3),

    # Hidden layer 2
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.3),

    # Output layer
    layers.Dense(1, activation='sigmoid')  # Binary classification
])

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.Recall(name='recall')]
)

# Early stopping
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

# Train with scaling (MANDATORY for NNs)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

history = model.fit(
    X_train_scaled, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=256,
    class_weight=class_weight_dict,
    callbacks=[early_stop],
    verbose=1
)

# Predict
y_proba_nn = model.predict(X_test_scaled)
y_pred_nn = (y_proba_nn >= 0.5).astype(int).flatten()
```

**Alternative: Deeper Network (If Needed)**

```python
model = Sequential([
    layers.Dense(128, activation='relu', input_shape=(3,)),
    layers.BatchNormalization(),
    layers.Dropout(0.4),

    layers.Dense(64, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.4),

    layers.Dense(32, activation='relu'),
    layers.Dropout(0.3),

    layers.Dense(1, activation='sigmoid')
])
```

### 7. Hyperparameter Tuning Strategy

**Key Hyperparameters:**

```python
param_grid = {
    # Architecture
    'hidden_layers': [(64, 32), (128, 64), (128, 64, 32)],

    # Regularization
    'dropout_rate': [0.2, 0.3, 0.4],

    # Optimizer
    'learning_rate': [0.0001, 0.001, 0.01],
    'optimizer': ['adam', 'rmsprop'],

    # Training
    'batch_size': [128, 256, 512],
    'epochs': [50, 100, 200],  # With early stopping

    # Class weights
    'class_weight': [None, 'balanced', {0: 1, 1: 3}],
}
```

**Using Keras Tuner:**

```python
import keras_tuner as kt

def build_model(hp):
    model = Sequential()

    # Tune number of layers and units
    for i in range(hp.Int('num_layers', 1, 3)):
        model.add(layers.Dense(
            units=hp.Int(f'units_{i}', min_value=32, max_value=128, step=32),
            activation='relu'
        ))
        model.add(layers.Dropout(hp.Float(f'dropout_{i}', 0.2, 0.5, step=0.1)))

    model.add(layers.Dense(1, activation='sigmoid'))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(hp.Float('learning_rate', 1e-4, 1e-2, sampling='log')),
        loss='binary_crossentropy',
        metrics=[tf.keras.metrics.Recall()]
    )
    return model

tuner = kt.Hyperband(
    build_model,
    objective=kt.Objective('val_recall', direction='max'),
    max_epochs=50,
    directory='tuning',
    project_name='earthquake_nn'
)

tuner.search(X_train_scaled, y_train, validation_split=0.2)
```

### 8. Computational Requirements

**Training Time (2.9M records, CPU):**
- Simple network (2 layers): ~10-30 minutes (50-100 epochs)
- Deeper network (3-4 layers): ~20-60 minutes
- **Much slower than RF (~10 min) or LightGBM (~5 min)**

**Training Time (GPU):**
- 3-10x faster: ~3-10 minutes
- **Requires:** TensorFlow with CUDA support

**Memory:**
- Model size: ~1-10 MB (very small for 3 features)
- Training memory: 2-5 GB (batch processing)

**Recommendation:** Use GPU if available, otherwise NN training is inefficient compared to RF/LightGBM.

## Comparative Analysis: When to Use Neural Networks vs Ensemble Methods

### Decision Tree

**Use Neural Networks When:**
- ❌ High-dimensional data (>100 features) → **NO** (only 3 features)
- ❌ Image/text/audio data → **NO** (tabular data)
- ❌ Need representation learning → **NO** (features already meaningful)
- ❌ Transfer learning available → **NO**
- ✅ Very large datasets (>10M) with GPU → **PARTIAL** (2.9M is borderline)
- ❌ Complex non-linear patterns trees can't capture → **NO** (geographic patterns tree-friendly)

**Use Ensemble Methods (RF, LightGBM) When:**
- ✅ Tabular data with few features → **YES** (3 features)
- ✅ Need interpretability → **YES**
- ✅ Fast training required → **YES**
- ✅ Limited hyperparameter tuning time → **YES**
- ✅ No GPU available → **YES**
- ✅ Need feature importance → **YES**

**Verdict for Earthquake Data:** **Ensemble methods (RF, LightGBM) strongly preferred over Neural Networks.**

### Performance Expectations

| Model | Expected Accuracy | Expected Recall | Training Time | Interpretability |
|-------|------------------|-----------------|---------------|------------------|
| KNN | 97% | 98.5% | Fast | Low |
| Decision Tree | 89% | 88.9% | Very Fast | High |
| Random Forest | 96-97% | 96-98% | Moderate | Medium |
| LightGBM | 97-99% | 97-99% | Fast | Medium |
| **Neural Network** | **95-97%** | **95-97%** | **Slow** | **Low** |

**Prediction:** NN will likely **underperform** or **match** RF/LightGBM, while being slower and harder to tune.

## Implementation Recommendations

### Integration with Existing Code (Optional)

**Only implement if required for comparison or educational purposes.**

```python
# After LightGBM section, add:

# Step 10: Train and evaluate Neural Network model
print("\n[10/11] Training Neural Network Classifier...")
import tensorflow as tf
from tensorflow.keras import layers, Sequential
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler

# Calculate class weights
from sklearn.utils.class_weight import compute_class_weight
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = {i: w for i, w in enumerate(class_weights)}

# Scale features (MANDATORY for NN)
scaler_nn = StandardScaler()
X_train_scaled_nn = scaler_nn.fit_transform(X_train)
X_test_scaled_nn = scaler_nn.transform(X_test)

# Build model
nn_model = Sequential([
    layers.Dense(64, activation='relu', input_shape=(3,)),
    layers.Dropout(0.3),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])

nn_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.Recall(name='recall')]
)

# Early stopping
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=0)

# Train
print("Training Neural Network (this may take 10-30 minutes)...")
history = nn_model.fit(
    X_train_scaled_nn, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=256,
    class_weight=class_weight_dict,
    callbacks=[early_stop],
    verbose=0  # Suppress training output
)
print("✓ Neural Network model trained")

# Predict
y_proba_nn = nn_model.predict(X_test_scaled_nn, verbose=0)
y_pred_nn = (y_proba_nn >= 0.5).astype(int).flatten()

nn_accuracy = accuracy_score(y_test, y_pred_nn)
nn_recall_shallow = recall_score(y_test, y_pred_nn, pos_label=1)
nn_precision_shallow = precision_score(y_test, y_pred_nn, pos_label=1)
nn_f1_shallow = f1_score(y_test, y_pred_nn, pos_label=1)

print(f"\nNeural Network Results:")
print(f"  Accuracy: {nn_accuracy:.4f}")
print(f"  Recall (Shallow): {nn_recall_shallow:.4f}")
print(f"  Precision (Shallow): {nn_precision_shallow:.4f}")
print(f"  F1-Score (Shallow): {nn_f1_shallow:.4f}")

# Update comparison
comparison_df = pd.DataFrame({
    'Model': ['KNN', 'Decision Tree', 'Random Forest', 'LightGBM', 'Neural Network'],
    'Accuracy': [knn_accuracy, dt_accuracy, rf_accuracy, lgb_accuracy, nn_accuracy],
    'Recall (Shallow)': [knn_recall_shallow, dt_recall_shallow, rf_recall_shallow, lgb_recall_shallow, nn_recall_shallow],
    'Precision (Shallow)': [knn_precision_shallow, dt_precision_shallow, rf_precision_shallow, lgb_precision_shallow, nn_precision_shallow],
    'F1-Score (Shallow)': [knn_f1_shallow, dt_f1_shallow, rf_f1_shallow, lgb_f1_shallow, nn_f1_shallow]
})
```

## Common Pitfalls

1. **Forgetting to scale features:** NNs require StandardScaler, will fail otherwise
2. **Too complex architecture:** 10+ layers for 3 features is overkill
3. **No dropout/regularization:** Will overfit despite large dataset
4. **Ignoring early stopping:** Wastes time training unnecessary epochs
5. **Not using class_weight:** Poor recall on imbalanced data
6. **Using CPU for large datasets:** Training will be very slow
7. **Comparing with unscaled ensemble methods:** Unfair comparison (NNs need scaling, RF/LightGBM don't)

## Expected Results for Earthquake Dataset

**Predictions (Neural Network):**
- **Accuracy:** 95-97% (likely lower than LightGBM's 98-99%)
- **Recall (Shallow):** 95-97% (likely lower than KNN's 98.5% and LightGBM's 98%+)
- **Precision (Shallow):** 94-96%
- **F1-Score:** 95-97%
- **Training Time:** 10-30 minutes (CPU), 3-10 minutes (GPU)

**Reality Check:**
- NN will likely **NOT outperform** Random Forest or LightGBM
- Will be **slower to train** and **harder to tune**
- Provides **less interpretability** (no feature importance)

## Conclusion

Neural Networks are **NOT RECOMMENDED** as priority for earthquake depth classification because:

1. ❌ Low-dimensional tabular data (3 features) → Ensemble methods excel
2. ❌ Slower training than RF/LightGBM (10-30 min vs 5-15 min)
3. ❌ More complex hyperparameter tuning
4. ❌ Requires mandatory feature scaling (adds preprocessing step)
5. ❌ Lower interpretability (no feature importance insights)
6. ❌ Likely to **underperform** or **match** LightGBM while being less efficient
7. ❌ Overfitting risk without proper regularization

**Strong Recommendation:**
1. **Implement Random Forest** (Research Report 01) as 1st new algorithm
2. **Implement LightGBM** (Research Report 02) as 2nd new algorithm
3. **Skip Neural Network** OR implement as **optional 3rd comparison** for learning purposes only

**If you must implement NN:**
- Use simple architecture (2-3 hidden layers, 32-64 neurons)
- Apply Dropout (0.3) + Early Stopping
- Use class_weight for recall optimization
- Scale features with StandardScaler
- Don't expect performance gains over RF/LightGBM

**Final Algorithm Selection:** **Random Forest + LightGBM** (best balance of performance, speed, interpretability for this task)
