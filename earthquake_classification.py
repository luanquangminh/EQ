import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

print("="*80)
print("EARTHQUAKE DEPTH CLASSIFICATION")
print("Models: K-Nearest Neighbors (KNN) & Decision Tree Classifier")
print("="*80)

# Step 1: Load and explore data
print("\n[1/7] Loading earthquake data...")
df = pd.read_csv('final_earthquake_data_2002_2025.csv')
print(f"[OK] Loaded {len(df):,} records")
print(f"[OK] Columns: {list(df.columns)}")

# Step 2: Create depth categories
print("\n[2/7] Creating depth categories...")
# Shallow: 0-70km (Nông), Non-Shallow: >70km
df['Depth_Category'] = (df['Depth'] <= 70).astype(int)  # 1 = Shallow, 0 = Non-Shallow

shallow_count = (df['Depth_Category'] == 1).sum()
non_shallow_count = (df['Depth_Category'] == 0).sum()

print(f"[OK] Shallow earthquakes (0-70km): {shallow_count:,} ({shallow_count/len(df)*100:.2f}%)")
print(f"[OK] Non-Shallow earthquakes (>70km): {non_shallow_count:,} ({non_shallow_count/len(df)*100:.2f}%)")

# Step 3: Prepare features and target
print("\n[3/7] Preparing features and target...")
# Select features: Latitude, Longitude, Magnitude
feature_columns = ['Latitude', 'Longitude', 'Magnitude']

# Remove rows with missing values in features or target
df_clean = df[feature_columns + ['Depth_Category']].dropna()
print(f"[OK] Records after removing NaN: {len(df_clean):,}")

X = df_clean[feature_columns].values
y = df_clean['Depth_Category'].values

print(f"[OK] Features shape: {X.shape}")
print(f"[OK] Target shape: {y.shape}")

# Step 4: Split train/test data and scale features
print("\n[4/7] Splitting data and scaling features...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"[OK] Training set: {X_train.shape[0]:,} samples")
print(f"[OK] Test set: {X_test.shape[0]:,} samples")

# Scale features (important for KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("[OK] Features scaled using StandardScaler")

# Step 5: Train and evaluate KNN model
print("\n[5/7] Training K-Nearest Neighbors (KNN)...")
knn = KNeighborsClassifier(n_neighbors=5, weights='distance')
knn.fit(X_train_scaled, y_train)
print("[OK] KNN model trained")

y_pred_knn = knn.predict(X_test_scaled)

knn_accuracy = accuracy_score(y_test, y_pred_knn)
knn_recall_shallow = recall_score(y_test, y_pred_knn, pos_label=1)
knn_precision_shallow = precision_score(y_test, y_pred_knn, pos_label=1)
knn_f1_shallow = f1_score(y_test, y_pred_knn, pos_label=1)

print(f"\nKNN Results:")
print(f"  Accuracy: {knn_accuracy:.4f}")
print(f"  Recall (Shallow): {knn_recall_shallow:.4f} (Priority)")
print(f"  Precision (Shallow): {knn_precision_shallow:.4f}")
print(f"  F1-Score (Shallow): {knn_f1_shallow:.4f}")

# Step 6: Train and evaluate Decision Tree model
print("\n[6/7] Training Decision Tree Classifier...")
dt = DecisionTreeClassifier(
    max_depth=10,
    min_samples_split=100,
    class_weight='balanced',
    random_state=42
)
dt.fit(X_train, y_train)
print("[OK] Decision Tree model trained")

y_pred_dt = dt.predict(X_test)

dt_accuracy = accuracy_score(y_test, y_pred_dt)
dt_recall_shallow = recall_score(y_test, y_pred_dt, pos_label=1)
dt_precision_shallow = precision_score(y_test, y_pred_dt, pos_label=1)
dt_f1_shallow = f1_score(y_test, y_pred_dt, pos_label=1)

print(f"\nDecision Tree Results:")
print(f"  Accuracy: {dt_accuracy:.4f}")
print(f"  Recall (Shallow): {dt_recall_shallow:.4f} (Priority)")
print(f"  Precision (Shallow): {dt_precision_shallow:.4f}")
print(f"  F1-Score (Shallow): {dt_f1_shallow:.4f}")

# Step 7: Compare models
print("\n" + "="*80)
print("[7/7] MODEL COMPARISON")
print("="*80)

comparison_df = pd.DataFrame({
    'Model': ['KNN', 'Decision Tree'],
    'Accuracy': [knn_accuracy, dt_accuracy],
    'Recall (Shallow)': [knn_recall_shallow, dt_recall_shallow],
    'Precision (Shallow)': [knn_precision_shallow, dt_precision_shallow],
    'F1-Score (Shallow)': [knn_f1_shallow, dt_f1_shallow]
})

print("\n" + comparison_df.to_string(index=False))

# Determine best model based on Recall (priority metric)
best_model = 'KNN' if knn_recall_shallow > dt_recall_shallow else 'Decision Tree'
print(f"\n(Best) Best Model (based on Recall): {best_model}")

# Detailed classification reports
print("\n" + "="*80)
print("DETAILED CLASSIFICATION REPORTS")
print("="*80)

print("\nKNN Classification Report:")
print(classification_report(y_test, y_pred_knn, target_names=['Non-Shallow', 'Shallow']))

print("\nDecision Tree Classification Report:")
print(classification_report(y_test, y_pred_dt, target_names=['Non-Shallow', 'Shallow']))

# Confusion Matrices
print("\n" + "="*80)
print("CONFUSION MATRICES")
print("="*80)

cm_knn = confusion_matrix(y_test, y_pred_knn)
cm_dt = confusion_matrix(y_test, y_pred_dt)

print("\nKNN Confusion Matrix:")
print("                Predicted")
print("              Non-Shallow  Shallow")
print(f"Actual Non-S    {cm_knn[0,0]:>6d}    {cm_knn[0,1]:>6d}")
print(f"       Shallow  {cm_knn[1,0]:>6d}    {cm_knn[1,1]:>6d}")

print("\nDecision Tree Confusion Matrix:")
print("                Predicted")
print("              Non-Shallow  Shallow")
print(f"Actual Non-S    {cm_dt[0,0]:>6d}    {cm_dt[0,1]:>6d}")
print(f"       Shallow  {cm_dt[1,0]:>6d}    {cm_dt[1,1]:>6d}")

# Visualization
print("\n" + "="*80)
print("GENERATING VISUALIZATIONS")
print("="*80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Model Comparison - Metrics
ax1 = axes[0, 0]
metrics = ['Accuracy', 'Recall\n(Shallow)', 'Precision\n(Shallow)', 'F1-Score\n(Shallow)']
knn_scores = [knn_accuracy, knn_recall_shallow, knn_precision_shallow, knn_f1_shallow]
dt_scores = [dt_accuracy, dt_recall_shallow, dt_precision_shallow, dt_f1_shallow]

x = np.arange(len(metrics))
width = 0.35

ax1.bar(x - width/2, knn_scores, width, label='KNN', color='#4ECDC4')
ax1.bar(x + width/2, dt_scores, width, label='Decision Tree', color='#FF6B6B')
ax1.set_ylabel('Score')
ax1.set_title('Model Performance Comparison', fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(metrics)
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')
ax1.set_ylim(0, 1.1)

# Add value labels on bars
for i, (knn_score, dt_score) in enumerate(zip(knn_scores, dt_scores)):
    ax1.text(i - width/2, knn_score + 0.02, f'{knn_score:.3f}', ha='center', fontsize=9)
    ax1.text(i + width/2, dt_score + 0.02, f'{dt_score:.3f}', ha='center', fontsize=9)

# Plot 2: KNN Confusion Matrix
ax2 = axes[0, 1]
sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Blues', ax=ax2, cbar=False)
ax2.set_title('KNN Confusion Matrix', fontweight='bold')
ax2.set_xlabel('Predicted')
ax2.set_ylabel('Actual')
ax2.set_xticklabels(['Non-Shallow', 'Shallow'])
ax2.set_yticklabels(['Non-Shallow', 'Shallow'])

# Plot 3: Decision Tree Confusion Matrix
ax3 = axes[1, 0]
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Oranges', ax=ax3, cbar=False)
ax3.set_title('Decision Tree Confusion Matrix', fontweight='bold')
ax3.set_xlabel('Predicted')
ax3.set_ylabel('Actual')
ax3.set_xticklabels(['Non-Shallow', 'Shallow'])
ax3.set_yticklabels(['Non-Shallow', 'Shallow'])

# Plot 4: Class Distribution
ax4 = axes[1, 1]
class_counts = [non_shallow_count, shallow_count]
colors = ['#96CEB4', '#FFEAA7']
ax4.pie(class_counts, labels=['Non-Shallow\n(>70km)', 'Shallow\n(0-70km)'],
        autopct='%1.1f%%', colors=colors, startangle=90)
ax4.set_title('Depth Category Distribution', fontweight='bold')

plt.tight_layout()
plt.savefig('earthquake_classification_results.png', dpi=300, bbox_inches='tight')
print("[OK] Saved visualization: earthquake_classification_results.png")

# Save results to CSV
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

results_summary = pd.DataFrame({
    'Metric': ['Accuracy', 'Recall (Shallow)', 'Precision (Shallow)', 'F1-Score (Shallow)'],
    'KNN': [knn_accuracy, knn_recall_shallow, knn_precision_shallow, knn_f1_shallow],
    'Decision Tree': [dt_accuracy, dt_recall_shallow, dt_precision_shallow, dt_f1_shallow]
})
results_summary.to_csv('model_comparison_results.csv', index=False)
print("[OK] Saved results: model_comparison_results.csv")

print("\n" + "="*80)
print("CLASSIFICATION COMPLETE!")
print("="*80)
print(f"\n[Goal] Primary Metric: Recall (Shallow) - Minimizes missed shallow earthquakes")
print(f"[Result] Best Model: {best_model}")
print(f"[Files] Output Files:")
print(f"   - earthquake_classification_results.png")
print(f"   - model_comparison_results.csv")
print("="*80)
