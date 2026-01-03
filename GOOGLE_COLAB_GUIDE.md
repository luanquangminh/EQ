# Google Colab Guide - USGS Earthquake Data Preprocessing

This guide will help you preprocess USGS earthquake data using Google Colab.

## Table of Contents
1. [Setup Google Colab](#1-setup-google-colab)
2. [Upload Data Files](#2-upload-data-files)
3. [Install Dependencies](#3-install-dependencies)
4. [Upload Preprocessing Scripts](#4-upload-preprocessing-scripts)
5. [Run Preprocessing](#5-run-preprocessing)
6. [Download Processed Data](#6-download-processed-data)
7. [Troubleshooting](#7-troubleshooting)

---

## 1. Setup Google Colab

### Step 1.1: Open Google Colab
1. Go to [Google Colab](https://colab.research.google.com/)
2. Sign in with your Google account
3. Click **File → New Notebook**

### Step 1.2: Check Python Version
Run this in a code cell:

```python
!python --version
```

Expected output: `Python 3.10.x` or higher

---

## 2. Upload Data Files

You have two options to upload your earthquake data files to Google Colab:

### Option A: Upload from Local Computer (Recommended for files < 500MB)

```python
from google.colab import files
import os

# Create data directory
os.makedirs('data', exist_ok=True)

# Upload files
print("📂 Please select your earthquake data files...")
uploaded = files.upload()

# Move uploaded files to data directory
for filename in uploaded.keys():
    os.rename(filename, f'data/{filename}')
    print(f"✅ Uploaded: {filename}")
```

**Instructions:**
1. Run the cell above
2. Click "Choose Files" button
3. Select all 4 CSV files:
   - `usgs_earthquake_data_2002_2011.csv`
   - `usgs_earthquake_data_2011_2013.csv`
   - `usgs_earthquake_data_2013_2015.csv`
   - `usgs_earthquake_data_2015_2025.csv`
4. Wait for upload to complete (may take several minutes for large files)

### Option B: Upload from Google Drive (Recommended for large files)

```python
from google.colab import drive
import shutil
import os

# Mount Google Drive
drive.mount('/content/drive')

# Create data directory
os.makedirs('data', exist_ok=True)

# Copy files from Google Drive to Colab
# IMPORTANT: Update the path below to match your Google Drive folder
drive_folder = '/content/drive/MyDrive/earthquake_data/'

files_to_copy = [
    'usgs_earthquake_data_2002_2011.csv',
    'usgs_earthquake_data_2011_2013.csv',
    'usgs_earthquake_data_2013_2015.csv',
    'usgs_earthquake_data_2015_2025.csv'
]

for filename in files_to_copy:
    src = drive_folder + filename
    dst = f'data/{filename}'
    if os.path.exists(src):
        shutil.copy(src, dst)
        print(f"✅ Copied: {filename}")
    else:
        print(f"❌ Not found: {src}")
```

**Instructions:**
1. First, upload your CSV files to Google Drive
2. Run the cell above
3. Click the link to authorize Google Drive access
4. Update the `drive_folder` path to match your folder in Google Drive

### Verify Files Were Uploaded

```python
!ls -lh data/
```

You should see all 4 CSV files listed.

---

## 3. Install Dependencies

Run this cell to install required Python packages:

```python
print("📦 Installing required packages...")
!pip install pandas numpy requests -q

print("✅ Installation complete!")

# Verify installation
import pandas as pd
import numpy as np
import requests

print(f"✅ pandas version: {pd.__version__}")
print(f"✅ numpy version: {np.__version__}")
print(f"✅ requests version: {requests.__version__}")
```

---

## 4. Upload Preprocessing Scripts

### Step 4.1: Upload the Main Preprocessing Class

Create a new code cell and paste the entire content of `usgs_earthquake_preprocessing.py`:

```python
%%writefile usgs_earthquake_preprocessing.py

# PASTE THE ENTIRE CONTENT OF usgs_earthquake_preprocessing.py HERE
# (You can copy it from your local file)
```

**Alternative: Upload the file directly**

```python
from google.colab import files

print("📂 Please upload 'usgs_earthquake_preprocessing.py'...")
uploaded = files.upload()
print("✅ Preprocessing script uploaded!")
```

### Step 4.2: Upload the Individual Processing Script

Create a new code cell and paste the entire content of `process_individual_files.py`:

```python
%%writefile process_individual_files.py

# PASTE THE ENTIRE CONTENT OF process_individual_files.py HERE
# (You can copy it from your local file)
```

### Step 4.3: Verify Scripts Were Uploaded

```python
!ls -lh *.py
```

You should see:
- `usgs_earthquake_preprocessing.py`
- `process_individual_files.py`

---

## 5. Run Preprocessing

### Option A: Process All Files Individually (Recommended)

This will create 4 separate processed files.

```python
# Run the preprocessing
!python process_individual_files.py
```

### Option B: Process Files One by One (Manual Control)

If you want more control, you can process each file manually:

```python
from usgs_earthquake_preprocessing import USGSEarthquakeProcessor

# Process 2002-2011 data
print("="*80)
print("Processing 2002-2011 data...")
print("="*80)

processor1 = USGSEarthquakeProcessor()
processor1.load_data_from_file('data/usgs_earthquake_data_2002_2011.csv')
processor1.drop_columns(['dmin', 'magError', 'magNst'])
processor1.impute_missing_values(['nst', 'gap', 'horizontalError'], method='mean')
processor1.convert_time_format('time')
processor1.feature_engineering()
processor1.remove_duplicates()
processor1.standardize_columns()
processor1.save_processed_data('processed_2002_2011.csv')

print("✅ Completed processing 2002-2011 data!")
```

Repeat for other files by changing the file paths.

### Option C: Quick Processing with All Data Combined

If you want one combined file:

```python
from usgs_earthquake_preprocessing import USGSEarthquakeProcessor
import pandas as pd
import os

# Load all files
data_files = [
    'data/usgs_earthquake_data_2002_2011.csv',
    'data/usgs_earthquake_data_2011_2013.csv',
    'data/usgs_earthquake_data_2013_2015.csv',
    'data/usgs_earthquake_data_2015_2025.csv'
]

all_data = []
for file in data_files:
    print(f"Loading {file}...")
    df = pd.read_csv(file)
    all_data.append(df)
    print(f"  ✅ Loaded {len(df):,} records")

# Combine all data
combined_df = pd.concat(all_data, ignore_index=True)
print(f"\n✅ Combined total: {len(combined_df):,} records")

# Process combined data
processor = USGSEarthquakeProcessor()
processor.raw_data = combined_df
processor.drop_columns(['dmin', 'magError', 'magNst'])
processor.impute_missing_values(['nst', 'gap', 'horizontalError'], method='mean')
processor.convert_time_format('time')
processor.feature_engineering()
processor.remove_duplicates()
processor.standardize_columns()
processor.save_processed_data('processed_combined_2002_2025.csv')

print("\n✅ Processing complete!")
```

---

## 6. Download Processed Data

### Check Processed Files

```python
!ls -lh processed_*.csv
```

### Option A: Download Individual Files

```python
from google.colab import files

# Download all processed files
processed_files = [
    'processed_2002_2011.csv',
    'processed_2011_2013.csv',
    'processed_2013_2015.csv',
    'processed_2015_2025.csv'
]

for filename in processed_files:
    if os.path.exists(filename):
        print(f"📥 Downloading {filename}...")
        files.download(filename)
        print(f"✅ Downloaded: {filename}")
```

### Option B: Save to Google Drive

```python
from google.colab import drive
import shutil

# Mount Google Drive if not already mounted
drive.mount('/content/drive')

# Create output folder in Google Drive
output_folder = '/content/drive/MyDrive/processed_earthquake_data/'
os.makedirs(output_folder, exist_ok=True)

# Copy processed files to Google Drive
processed_files = [
    'processed_2002_2011.csv',
    'processed_2011_2013.csv',
    'processed_2013_2015.csv',
    'processed_2015_2025.csv'
]

for filename in processed_files:
    if os.path.exists(filename):
        dst = output_folder + filename
        shutil.copy(filename, dst)
        print(f"✅ Saved to Google Drive: {filename}")

print(f"\n✅ All files saved to: {output_folder}")
```

### Option C: Create ZIP Archive

For easier downloading of multiple files:

```python
!zip -r processed_earthquake_data.zip processed_*.csv

print("✅ Created ZIP archive")
!ls -lh processed_earthquake_data.zip

# Download the ZIP file
from google.colab import files
files.download('processed_earthquake_data.zip')
```

---

## 7. Troubleshooting

### Problem: Out of Memory Error

**Solution:** Process files one at a time instead of all together.

```python
# Process one file at a time
from usgs_earthquake_preprocessing import USGSEarthquakeProcessor

files_to_process = [
    ('data/usgs_earthquake_data_2002_2011.csv', 'processed_2002_2011.csv'),
    ('data/usgs_earthquake_data_2011_2013.csv', 'processed_2011_2013.csv'),
    ('data/usgs_earthquake_data_2013_2015.csv', 'processed_2013_2015.csv'),
    ('data/usgs_earthquake_data_2015_2025.csv', 'processed_2015_2025.csv'),
]

for input_file, output_file in files_to_process:
    print(f"\n{'='*60}")
    print(f"Processing: {input_file}")
    print('='*60)

    processor = USGSEarthquakeProcessor()
    processor.run_complete_pipeline(
        data_source=input_file,
        output_path=output_file
    )

    # Free memory
    del processor
    import gc
    gc.collect()

    print(f"✅ Completed: {output_file}\n")
```

### Problem: Upload Times Out

**Solution:** Use Google Drive method (Option B in Step 2).

### Problem: Can't Find Files

**Solution:** Check current directory and file locations:

```python
# Check current directory
print("Current directory:")
!pwd

# List all files
print("\nAll files in current directory:")
!ls -la

# List files in data directory
print("\nFiles in data/ directory:")
!ls -la data/
```

### Problem: Missing Dependencies

**Solution:** Reinstall packages:

```python
!pip uninstall pandas numpy requests -y
!pip install pandas numpy requests --upgrade
```

---

## Complete Workflow Example

Here's a complete end-to-end workflow you can run in Google Colab:

```python
# ============================================================================
# COMPLETE WORKFLOW - COPY THIS ENTIRE CELL
# ============================================================================

# Step 1: Install dependencies
print("📦 Step 1: Installing dependencies...")
!pip install pandas numpy requests -q

# Step 2: Create data directory
import os
os.makedirs('data', exist_ok=True)
print("✅ Created data directory")

# Step 3: Upload files
from google.colab import files
print("\n📂 Step 2: Please upload your earthquake data files...")
uploaded = files.upload()

for filename in uploaded.keys():
    os.rename(filename, f'data/{filename}')
print("✅ Files uploaded to data/ directory")

# Step 4: Upload preprocessing scripts
print("\n📂 Step 3: Please upload 'usgs_earthquake_preprocessing.py'...")
uploaded = files.upload()

print("\n📂 Step 4: Please upload 'process_individual_files.py'...")
uploaded = files.upload()

print("✅ Scripts uploaded")

# Step 5: Run preprocessing
print("\n⚙️  Step 5: Running preprocessing...")
!python process_individual_files.py

# Step 6: Check results
print("\n📊 Step 6: Processed files:")
!ls -lh processed_*.csv

# Step 7: Download results
print("\n📥 Step 7: Creating ZIP archive for download...")
!zip -r processed_earthquake_data.zip processed_*.csv
files.download('processed_earthquake_data.zip')

print("\n✅ COMPLETE! Check your downloads folder for the ZIP file.")
```

---

## Data Analysis Examples

After preprocessing, you can analyze the data directly in Colab:

### Load Processed Data

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load one of the processed files
df = pd.read_csv('processed_2002_2011.csv')

# Display basic info
print(f"Dataset shape: {df.shape}")
print(f"\nColumns: {list(df.columns)}")
print(f"\nFirst few rows:")
df.head()
```

### Visualize Magnitude Distribution

```python
plt.figure(figsize=(12, 6))

# Magnitude histogram
plt.subplot(1, 2, 1)
df['Magnitude'].hist(bins=50, edgecolor='black')
plt.xlabel('Magnitude')
plt.ylabel('Frequency')
plt.title('Magnitude Distribution')

# Magnitude category distribution
plt.subplot(1, 2, 2)
df['magnitude_category'].value_counts().sort_index().plot(kind='bar')
plt.xlabel('Category')
plt.ylabel('Count')
plt.title('Earthquake Categories')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()
```

### Visualize Temporal Distribution

```python
# Earthquakes per year
yearly_counts = df.groupby('year').size()

plt.figure(figsize=(14, 6))
yearly_counts.plot(kind='bar')
plt.xlabel('Year')
plt.ylabel('Number of Earthquakes')
plt.title('Earthquake Frequency by Year')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

### Geographic Visualization

```python
# Plot earthquake locations
plt.figure(figsize=(14, 8))
scatter = plt.scatter(
    df['Longitude'],
    df['Latitude'],
    c=df['Magnitude'],
    cmap='YlOrRd',
    alpha=0.6,
    s=1
)
plt.colorbar(scatter, label='Magnitude')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Earthquake Locations Colored by Magnitude')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

---

## Tips for Google Colab

1. **Save Your Work**: Colab notebooks automatically save to Google Drive, but download important results.

2. **Runtime Limits**: Free Colab has runtime limits (~12 hours). For large datasets, consider:
   - Processing files individually
   - Saving intermediate results
   - Using Colab Pro for longer runtimes

3. **GPU/TPU**: This preprocessing doesn't need GPU, but it's available if you need it:
   - Go to **Runtime → Change runtime type → Hardware accelerator → GPU**

4. **Keyboard Shortcuts**:
   - `Ctrl/Cmd + Enter`: Run current cell
   - `Shift + Enter`: Run cell and move to next
   - `Ctrl/Cmd + M B`: Insert cell below

5. **Check Memory Usage**:
   ```python
   !free -h
   ```

6. **Clear Output**:
   - Right-click on output area → Clear output

---

## Additional Resources

- **USGS Earthquake Catalog**: https://earthquake.usgs.gov/earthquakes/search/
- **Pandas Documentation**: https://pandas.pydata.org/docs/
- **Google Colab Guide**: https://colab.research.google.com/notebooks/intro.ipynb

---

## Summary

This guide covered:
- ✅ Setting up Google Colab environment
- ✅ Uploading earthquake data files
- ✅ Installing required packages
- ✅ Running preprocessing scripts
- ✅ Downloading processed results
- ✅ Troubleshooting common issues
- ✅ Basic data analysis examples

**Happy Earthquake Data Analysis! 🌍📊**
