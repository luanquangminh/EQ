# How to Merge Processed Files in Google Colab

After you've processed all 4 files individually in Google Colab, use this guide to merge them into one file.

---

## STEP 1: Merge All Processed Files

### What to do:
- Create a new code cell in your Colab notebook
- Copy the ENTIRE code below
- Paste it into the cell
- Press **Shift + Enter** to run it

### 📋 COPY THIS CODE:

```python
import pandas as pd
import os

print("="*80)
print("🔗 MERGING ALL PROCESSED FILES")
print("="*80)

# List of files to merge
files_to_merge = [
    'processed_2002_2011.csv',
    'processed_2011_2013.csv',
    'processed_2013_2015.csv',
    'processed_2015_2025.csv'
]

# Load all files
print("\n📂 Loading files...")
all_data = []

for i, filename in enumerate(files_to_merge, 1):
    if os.path.exists(filename):
        print(f"\n[{i}/4] Loading: {filename}")
        df = pd.read_csv(filename)
        print(f"   ✅ Loaded {len(df):,} records")
        all_data.append(df)
    else:
        print(f"\n[{i}/4] ⚠️ File not found: {filename}")

# Merge all dataframes
print("\n" + "="*80)
print("🔗 Merging dataframes...")
merged = pd.concat(all_data, ignore_index=True)
print(f"✅ Merged {len(merged):,} records")

# Remove duplicates
print("\n🔍 Checking for duplicates...")
before = len(merged)
merged = merged.drop_duplicates()
after = len(merged)
duplicates = before - after
print(f"   Removed {duplicates:,} duplicate records")

# Sort by timestamp
print("\n📅 Sorting by timestamp...")
if 'Timestamp' in merged.columns:
    merged['Timestamp'] = pd.to_datetime(merged['Timestamp'], format='mixed', utc=True)
    merged = merged.sort_values('Timestamp').reset_index(drop=True)
    print(f"✅ Sorted!")
    print(f"   Date range: {merged['Timestamp'].min()} to {merged['Timestamp'].max()}")

# Save merged file
print("\n💾 Saving merged file...")
output_file = 'merged_earthquake_data_2002_2025.csv'
merged.to_csv(output_file, index=False)

# Show file size
file_size_mb = os.path.getsize(output_file) / (1024 * 1024)

print("\n" + "="*80)
print("🎉 MERGE COMPLETE!")
print("="*80)
print(f"\n✅ File: {output_file}")
print(f"✅ Records: {len(merged):,}")
print(f"✅ Columns: {len(merged.columns)}")
print(f"✅ Size: {file_size_mb:.2f} MB")
print(f"✅ Duplicates removed: {duplicates:,}")

# Show statistics
print("\n📊 Quick Statistics:")
if 'Magnitude' in merged.columns:
    print(f"   Magnitude range: {merged['Magnitude'].min():.2f} to {merged['Magnitude'].max():.2f}")

if 'magnitude_category' in merged.columns:
    print("\n   Magnitude Distribution:")
    for cat, count in merged['magnitude_category'].value_counts().sort_index().items():
        pct = (count / len(merged) * 100)
        print(f"      {cat:10s}: {count:8,} ({pct:5.2f}%)")

print("\n" + "="*80)
```

### Expected result:
- You'll see all 4 files being loaded
- Merge statistics
- Final message: "🎉 MERGE COMPLETE!"
- A new file `merged_earthquake_data_2002_2025.csv` is created

**⏳ This may take 2-3 minutes to complete**

---

## STEP 2: Verify Merged File

### What to do:
- Create a new code cell
- Copy the code below
- Paste and run it

### 📋 COPY THIS CODE:

```python
# Check the merged file
print("📊 MERGED FILE INFORMATION")
print("="*80)

!ls -lh merged_earthquake_data_2002_2025.csv

# Load and inspect
df = pd.read_csv('merged_earthquake_data_2002_2025.csv')

print(f"\n✅ Total records: {len(df):,}")
print(f"✅ Total columns: {len(df.columns)}")

print("\n📋 Columns:")
for i, col in enumerate(df.columns, 1):
    print(f"   {i:2d}. {col}")

print("\n🔍 First 5 rows:")
df.head()
```

### Expected result:
- File size information
- Record and column counts
- List of all columns
- First 5 rows displayed

---

## STEP 3: Download Merged File

### Option A: Download Directly

### 📋 COPY THIS CODE:

```python
from google.colab import files

print("📥 Downloading merged file...")
files.download('merged_earthquake_data_2002_2025.csv')
print("✅ Check your Downloads folder!")
```

### Option B: Save to Google Drive

### 📋 COPY THIS CODE:

```python
from google.colab import drive
import shutil

# Mount Google Drive
drive.mount('/content/drive')

# Create output folder
output_folder = '/content/drive/MyDrive/processed_earthquake_data/'
os.makedirs(output_folder, exist_ok=True)

# Copy merged file to Google Drive
src = 'merged_earthquake_data_2002_2025.csv'
dst = output_folder + 'merged_earthquake_data_2002_2025.csv'

shutil.copy(src, dst)
print(f"✅ Saved to Google Drive: {dst}")
```

---

## STEP 4: Quick Data Analysis (Optional)

Want to visualize your merged data?

### 📋 COPY THIS CODE:

```python
import matplotlib.pyplot as plt

# Load merged data
df = pd.read_csv('merged_earthquake_data_2002_2025.csv')

# Convert timestamp for time-based analysis
df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='mixed', utc=True)
df['year'] = df['Timestamp'].dt.year

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Magnitude distribution
ax1 = axes[0, 0]
df['Magnitude'].hist(bins=50, ax=ax1, edgecolor='black')
ax1.set_xlabel('Magnitude')
ax1.set_ylabel('Frequency')
ax1.set_title('Magnitude Distribution (2002-2025)')
ax1.grid(True, alpha=0.3)

# 2. Earthquakes by category
ax2 = axes[0, 1]
df['magnitude_category'].value_counts().sort_index().plot(kind='bar', ax=ax2, color='coral')
ax2.set_xlabel('Category')
ax2.set_ylabel('Count')
ax2.set_title('Earthquake Categories')
ax2.tick_params(axis='x', rotation=45)

# 3. Earthquakes per year
ax3 = axes[1, 0]
yearly = df.groupby('year').size()
yearly.plot(kind='bar', ax=ax3, color='steelblue')
ax3.set_xlabel('Year')
ax3.set_ylabel('Number of Earthquakes')
ax3.set_title('Earthquake Frequency by Year')
ax3.tick_params(axis='x', rotation=45)

# 4. Depth distribution
ax4 = axes[1, 1]
df['depth_category'].value_counts().sort_index().plot(kind='bar', ax=ax4, color='green')
ax4.set_xlabel('Depth Category')
ax4.set_ylabel('Count')
ax4.set_title('Earthquake Depth Distribution')
ax4.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()

print("\n📊 Summary Statistics:")
print(f"Total earthquakes: {len(df):,}")
print(f"Time span: {df['Timestamp'].min()} to {df['Timestamp'].max()}")
print(f"Average magnitude: {df['Magnitude'].mean():.2f}")
print(f"Largest earthquake: {df['Magnitude'].max():.2f}")
```

---

## Summary

After completing these steps, you will have:

- ✅ One merged file: `merged_earthquake_data_2002_2025.csv`
- ✅ ~3 million earthquake records (2002-2025)
- ✅ 28 columns with all processed features
- ✅ Duplicates removed (from overlapping date ranges)
- ✅ Sorted chronologically by timestamp
- ✅ File size: ~729 MB

### What's in the Merged File:

**Original Data:**
- Timestamp, Latitude, Longitude, Depth, Magnitude
- magType, nst, gap, rms, net, id, updated, place, type
- horizontalError, depthError, status, locationSource, magSource

**Added Features:**
- year, month, day, hour, dayofweek, dayofyear
- energy (calculated from magnitude)
- magnitude_category (Small/Moderate/Strong/Major/Great)
- depth_category (Shallow/Intermediate/Deep)

---

## Troubleshooting

### Problem: "File not found"
**Solution:** Make sure you completed Steps 7-10 in the main processing guide first

### Problem: Out of memory
**Solution:**
- Click "Runtime" → "Manage sessions" → "Terminate" other sessions
- Click "Runtime" → "Restart runtime"
- Run the merge code again

### Problem: Merge takes too long
**Solution:** This is normal for large files. Wait 3-5 minutes.

---

**Happy Data Analysis! 🌍📊**
