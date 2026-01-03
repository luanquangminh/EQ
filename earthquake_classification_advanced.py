import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import time

print("="*80)
print("ADVANCED EARTHQUAKE DEPTH CLASSIFICATION")
print("Models: Random Forest & Gradient Boosting")
print("="*80)

# Step 1: Load and prepare data
print("\n[1/5] Loading and preparing earthquake data...")
df = pd.read_csv('final_earthquake_data_2002_2025.csv')
print(f"[OK] Loaded {len(df):,} records")

# Create depth categories (same as before)
df['Depth_Category'] = (df['Depth'] <= 70).astype(int)  # 1 = Shallow, 0 = Non-Shallow

# Prepare features and target
feature_columns = ['Latitude', 'Longitude', 'Magnitude']
df_clean = df[feature_columns + ['Depth_Category']].dropna()
print(f"[OK] Records after removing NaN: {len(df_clean):,}")

X = df_clean[feature_columns].values
y = df_clean['Depth_Category'].values

# Split data (same random_state for consistency)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"[OK] Training set: {X_train.shape[0]:,} samples")
print(f"[OK] Test set: {X_test.shape[0]:,} samples")

# Scale features (needed for some algorithms)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 2: Train Random Forest
print("\n[2/5] Training Random Forest Classifier...")
print("   Hyperparameters: n_estimators=100, max_depth=20, class_weight=balanced")
start_time = time.time()

rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=100,
    min_samples_leaf=50,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
    verbose=0
)
rf.fit(X_train, y_train)

rf_train_time = time.time() - start_time
print(f"[OK] Random Forest trained in {rf_train_time:.2f} seconds")

# Evaluate Random Forest
y_pred_rf = rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, y_pred_rf)
rf_recall_shallow = recall_score(y_test, y_pred_rf, pos_label=1)
rf_precision_shallow = precision_score(y_test, y_pred_rf, pos_label=1)
rf_f1_shallow = f1_score(y_test, y_pred_rf, pos_label=1)

print(f"\nRandom Forest Results:")
print(f"  Accuracy: {rf_accuracy:.4f}")
print(f"  Recall (Shallow): {rf_recall_shallow:.4f} (Priority)")
print(f"  Precision (Shallow): {rf_precision_shallow:.4f}")
print(f"  F1-Score (Shallow): {rf_f1_shallow:.4f}")
print(f"  Training Time: {rf_train_time:.2f}s")

# Feature Importance
feature_importance = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)

print(f"\nFeature Importance (Random Forest):")
for _, row in feature_importance.iterrows():
    print(f"  {row['Feature']:15s}: {row['Importance']:.4f}")

# Step 3: Train Gradient Boosting
print("\n[3/5] Training Gradient Boosting Classifier...")
print("   Hyperparameters: n_estimators=100, max_depth=10, learning_rate=0.1")
start_time = time.time()

gb_model = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=10,
    learning_rate=0.1,
    min_samples_split=100,
    min_samples_leaf=50,
    random_state=42,
    verbose=0
)
gb_model.fit(X_train, y_train)

gb_train_time = time.time() - start_time
print(f"[OK] Gradient Boosting trained in {gb_train_time:.2f} seconds")

# Evaluate Gradient Boosting
y_pred_gb = gb_model.predict(X_test)

gb_accuracy = accuracy_score(y_test, y_pred_gb)
gb_recall_shallow = recall_score(y_test, y_pred_gb, pos_label=1)
gb_precision_shallow = precision_score(y_test, y_pred_gb, pos_label=1)
gb_f1_shallow = f1_score(y_test, y_pred_gb, pos_label=1)

print(f"\nGradient Boosting Results:")
print(f"  Accuracy: {gb_accuracy:.4f}")
print(f"  Recall (Shallow): {gb_recall_shallow:.4f} (Priority)")
print(f"  Precision (Shallow): {gb_precision_shallow:.4f}")
print(f"  F1-Score (Shallow): {gb_f1_shallow:.4f}")
print(f"  Training Time: {gb_train_time:.2f}s")

# Feature Importance
feature_importance_gb = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': gb_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(f"\nFeature Importance (Gradient Boosting):")
for _, row in feature_importance_gb.iterrows():
    print(f"  {row['Feature']:15s}: {row['Importance']:.4f}")

# Step 4: Load previous results and compare all models
print("\n" + "="*80)
print("[4/5] COMPARING ALL 4 MODELS")
print("="*80)

# Load previous KNN and Decision Tree results
knn_accuracy = 0.9700
knn_recall = 0.9850
knn_precision = 0.9820
knn_f1 = 0.9835

dt_accuracy = 0.8971
dt_recall = 0.8891
dt_precision = 0.9969
dt_f1 = 0.9399

comparison_df = pd.DataFrame({
    'Model': ['KNN', 'Decision Tree', 'Random Forest', 'Gradient Boosting'],
    'Accuracy': [knn_accuracy, dt_accuracy, rf_accuracy, gb_accuracy],
    'Recall (Shallow)': [knn_recall, dt_recall, rf_recall_shallow, gb_recall_shallow],
    'Precision (Shallow)': [knn_precision, dt_precision, rf_precision_shallow, gb_precision_shallow],
    'F1-Score (Shallow)': [knn_f1, dt_f1, rf_f1_shallow, gb_f1_shallow],
    'Training Time (s)': ['N/A', 'N/A', f'{rf_train_time:.2f}', f'{gb_train_time:.2f}']
})

print("\n" + comparison_df.to_string(index=False))

# Determine best model based on Recall
best_recall = max(knn_recall, dt_recall, rf_recall_shallow, gb_recall_shallow)
if best_recall == knn_recall:
    best_model = 'KNN'
elif best_recall == rf_recall_shallow:
    best_model = 'Random Forest'
elif best_recall == gb_recall_shallow:
    best_model = 'Gradient Boosting'
else:
    best_model = 'Decision Tree'

print(f"\n(Best) Best Model (based on Recall): {best_model} ({best_recall:.4f})")

# Step 5: Generate comprehensive visualizations
print("\n" + "="*80)
print("[5/5] GENERATING COMPREHENSIVE VISUALIZATIONS")
print("="*80)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# Plot 1: Model Comparison - Accuracy
ax1 = axes[0, 0]
models = ['KNN', 'DT', 'RF', 'GB']
accuracies = [knn_accuracy, dt_accuracy, rf_accuracy, gb_accuracy]
colors = ['#4ECDC4', '#FF6B6B', '#95E1D3', '#FFEAA7']
bars = ax1.bar(models, accuracies, color=colors, edgecolor='black')
ax1.set_ylabel('Accuracy')
ax1.set_title('Model Accuracy Comparison', fontweight='bold')
ax1.set_ylim(0.85, 1.0)
ax1.grid(True, alpha=0.3, axis='y')
for bar, acc in zip(bars, accuracies):
    ax1.text(bar.get_x() + bar.get_width()/2, acc + 0.005, f'{acc:.4f}',
            ha='center', fontsize=10, fontweight='bold')

# Plot 2: Recall Comparison (Priority Metric)
ax2 = axes[0, 1]
recalls = [knn_recall, dt_recall, rf_recall_shallow, gb_recall_shallow]
bars = ax2.bar(models, recalls, color=colors, edgecolor='black')
ax2.set_ylabel('Recall (Shallow)')
ax2.set_title('Recall Comparison (Priority Metric)', fontweight='bold')
ax2.set_ylim(0.85, 1.0)
ax2.grid(True, alpha=0.3, axis='y')
for bar, rec in zip(bars, recalls):
    ax2.text(bar.get_x() + bar.get_width()/2, rec + 0.005, f'{rec:.4f}',
            ha='center', fontsize=10, fontweight='bold')

# Plot 3: Precision Comparison
ax3 = axes[0, 2]
precisions = [knn_precision, dt_precision, rf_precision_shallow, gb_precision_shallow]
bars = ax3.bar(models, precisions, color=colors, edgecolor='black')
ax3.set_ylabel('Precision (Shallow)')
ax3.set_title('Precision Comparison', fontweight='bold')
ax3.set_ylim(0.85, 1.0)
ax3.grid(True, alpha=0.3, axis='y')
for bar, prec in zip(bars, precisions):
    ax3.text(bar.get_x() + bar.get_width()/2, prec + 0.005, f'{prec:.4f}',
            ha='center', fontsize=10, fontweight='bold')

# Plot 4: Random Forest Confusion Matrix
ax4 = axes[1, 0]
cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=ax4, cbar=False)
ax4.set_title('Random Forest Confusion Matrix', fontweight='bold')
ax4.set_xlabel('Predicted')
ax4.set_ylabel('Actual')
ax4.set_xticklabels(['Non-Shallow', 'Shallow'])
ax4.set_yticklabels(['Non-Shallow', 'Shallow'])

# Plot 5: Gradient Boosting Confusion Matrix
ax5 = axes[1, 1]
cm_gb = confusion_matrix(y_test, y_pred_gb)
sns.heatmap(cm_gb, annot=True, fmt='d', cmap='YlOrBr', ax=ax5, cbar=False)
ax5.set_title('Gradient Boosting Confusion Matrix', fontweight='bold')
ax5.set_xlabel('Predicted')
ax5.set_ylabel('Actual')
ax5.set_xticklabels(['Non-Shallow', 'Shallow'])
ax5.set_yticklabels(['Non-Shallow', 'Shallow'])

# Plot 6: Feature Importance Comparison
ax6 = axes[1, 2]
x = np.arange(len(feature_columns))
width = 0.35
rf_importances = rf.feature_importances_
gb_importances = gb_model.feature_importances_ / gb_model.feature_importances_.sum()  # Normalize
ax6.bar(x - width/2, rf_importances, width, label='Random Forest', color='#95E1D3')
ax6.bar(x + width/2, gb_importances, width, label='Gradient Boosting', color='#FFEAA7')
ax6.set_ylabel('Importance')
ax6.set_title('Feature Importance Comparison', fontweight='bold')
ax6.set_xticks(x)
ax6.set_xticklabels(feature_columns)
ax6.legend()
ax6.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('earthquake_classification_advanced_results.png', dpi=300, bbox_inches='tight')
print("[OK] Saved visualization: earthquake_classification_advanced_results.png")

# Save comprehensive results
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

comparison_df.to_csv('all_models_comparison.csv', index=False)
print("[OK] Saved results: all_models_comparison.csv")

# Save detailed classification reports
print("\n" + "="*80)
print("DETAILED CLASSIFICATION REPORTS")
print("="*80)

print("\nRandom Forest Classification Report:")
print(classification_report(y_test, y_pred_rf, target_names=['Non-Shallow', 'Shallow']))

print("\nGradient Boosting Classification Report:")
print(classification_report(y_test, y_pred_gb, target_names=['Non-Shallow', 'Shallow']))

print("\n" + "="*80)
print("ADVANCED CLASSIFICATION COMPLETE!")
print("="*80)
print(f"\n[Goal] Primary Metric: Recall (Shallow) - Minimizes missed shallow earthquakes")
print(f"[Result] Best Model: {best_model} ({best_recall:.4f})")
print(f"[Files] Output Files:")
print(f"   - earthquake_classification_advanced_results.png")
print(f"   - all_models_comparison.csv")
print("="*80)
