# Step-by-Step Google Colab Guide (Copy-Paste Ready)

Follow these instructions exactly. Each step tells you what to copy and where to paste it.

---

## STEP 1: Open Google Colab

1. Go to: https://colab.research.google.com/
2. Sign in with your Google account
3. Click **"File"** → **"New notebook"**
4. You will see a blank notebook with one empty code cell

---

## STEP 2: Install Required Packages

### What to do:
- Click on the empty code cell (you'll see a cursor blinking)
- Copy the code below
- Paste it into the cell
- Press **Shift + Enter** to run it

### 📋 COPY THIS CODE:

```python
# Install required packages
print("📦 Installing packages...")
!pip install pandas numpy requests --quiet

# Verify installation
import pandas as pd
import numpy as np
import requests
import os

print("✅ Installation complete!")
print(f"✅ pandas version: {pd.__version__}")
print(f"✅ numpy version: {np.__version__}")
```

### Expected result:
You should see:
- "Installing packages..."
- "Installation complete!"
- Version numbers for pandas and numpy

**⏳ Wait for this to finish before moving to Step 3**

---

## STEP 3: Create Data Directory

### What to do:
- Click below the previous cell (a new cell will appear)
- Copy the code below
- Paste it into the new cell
- Press **Shift + Enter** to run it

### 📋 COPY THIS CODE:

```python
# Create directory for data files
os.makedirs('data', exist_ok=True)
print("✅ Created 'data' directory")
```

### Expected result:
You should see: "✅ Created 'data' directory"

---

## STEP 4: Upload Preprocessing Script

### What to do:
- Click below the previous cell to create a new cell
- Copy the ENTIRE code below (it's long!)
- Paste it into the new cell
- Press **Shift + Enter** to run it

### 📋 COPY THIS CODE (ALL OF IT):

```python
%%writefile usgs_earthquake_preprocessing.py
"""
USGS Earthquake Data Preprocessing Script
"""

import pandas as pd
import numpy as np
import requests
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class USGSEarthquakeProcessor:
    """
    Class to process earthquake data from USGS
    """

    def __init__(self, data_source=None):
        self.data_source = data_source
        self.raw_data = None
        self.processed_data = None

    def load_data_from_file(self, file_path):
        """Load data from CSV file"""
        print(f"📂 Reading file: {file_path}")

        try:
            self.raw_data = pd.read_csv(file_path)
            print(f"✅ Successfully loaded {len(self.raw_data)} records")
        except Exception as e:
            print(f"❌ Error loading file: {str(e)}")

    def explore_data(self):
        """Explore initial data"""
        if self.raw_data is None:
            print("⚠️ No data loaded yet")
            return

        print("\n" + "="*80)
        print("📊 DATA INFORMATION")
        print("="*80)

        print(f"\n🔢 Data shape: {self.raw_data.shape}")
        print(f"   - Rows: {self.raw_data.shape[0]}")
        print(f"   - Columns: {self.raw_data.shape[1]}")

        print(f"\n❓ Missing values:")
        missing = self.raw_data.isnull().sum()
        missing_percent = (missing / len(self.raw_data) * 100).round(2)

        missing_df = pd.DataFrame({
            'Column': missing.index,
            'Missing Count': missing.values,
            'Missing %': missing_percent.values
        })
        missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing %', ascending=False)

        if len(missing_df) > 0:
            print(missing_df.to_string(index=False))
        else:
            print("   ✅ No missing values")

    def drop_columns(self, columns_to_drop=['dmin', 'magError', 'magNst']):
        """Drop columns with too many missing values"""
        if self.raw_data is None:
            print("⚠️ No data to process")
            return

        print("\n" + "="*80)
        print("🗑️  DROPPING COLUMNS")
        print("="*80)

        existing_cols = [col for col in columns_to_drop if col in self.raw_data.columns]

        if existing_cols:
            print(f"\n✅ Dropping columns: {existing_cols}")

            for col in existing_cols:
                missing_pct = (self.raw_data[col].isnull().sum() / len(self.raw_data) * 100).round(2)
                print(f"   - {col}: {missing_pct}% missing")

            self.raw_data = self.raw_data.drop(columns=existing_cols)
            print(f"\n✅ Dropped {len(existing_cols)} columns")

    def impute_missing_values(self, columns_to_impute=['nst', 'gap', 'horizontalError'], method='mean'):
        """Impute missing values with mean"""
        if self.raw_data is None:
            print("⚠️ No data to process")
            return

        print("\n" + "="*80)
        print("🔧 IMPUTING MISSING VALUES")
        print("="*80)

        for col in columns_to_impute:
            if col in self.raw_data.columns:
                missing_before = self.raw_data[col].isnull().sum()

                if missing_before > 0:
                    if method == 'mean':
                        fill_value = self.raw_data[col].mean()
                    elif method == 'median':
                        fill_value = self.raw_data[col].median()
                    else:
                        fill_value = self.raw_data[col].mode()[0]

                    self.raw_data[col].fillna(fill_value, inplace=True)

                    print(f"\n✅ {col}:")
                    print(f"   - Missing: {missing_before}")
                    print(f"   - Filled with {method}: {fill_value:.4f}")

    def convert_time_format(self, time_column='time'):
        """Convert time format to datetime"""
        if self.raw_data is None:
            print("⚠️ No data to process")
            return

        print("\n" + "="*80)
        print("🕐 CONVERTING TIME FORMAT")
        print("="*80)

        if time_column not in self.raw_data.columns:
            print(f"⚠️ Column '{time_column}' not found")
            return

        try:
            print(f"\n📅 Converting column '{time_column}' to datetime...")

            self.raw_data[time_column] = pd.to_datetime(self.raw_data[time_column], utc=True)

            self.raw_data['year'] = self.raw_data[time_column].dt.year
            self.raw_data['month'] = self.raw_data[time_column].dt.month
            self.raw_data['day'] = self.raw_data[time_column].dt.day
            self.raw_data['hour'] = self.raw_data[time_column].dt.hour
            self.raw_data['dayofweek'] = self.raw_data[time_column].dt.dayofweek
            self.raw_data['dayofyear'] = self.raw_data[time_column].dt.dayofyear

            print(f"✅ Successfully converted!")
            print(f"\n🔍 Time range:")
            print(f"   - From: {self.raw_data[time_column].min()}")
            print(f"   - To: {self.raw_data[time_column].max()}")

        except Exception as e:
            print(f"❌ Error converting time: {str(e)}")

    def feature_engineering(self):
        """Create additional features"""
        if self.raw_data is None:
            print("⚠️ No data to process")
            return

        print("\n" + "="*80)
        print("⚙️  FEATURE ENGINEERING")
        print("="*80)

        if 'mag' in self.raw_data.columns:
            print("\n🔬 Creating energy column from magnitude...")
            self.raw_data['energy'] = 10 ** (1.5 * self.raw_data['mag'] + 4.8)
            print("✅ Created 'energy' column")

        if 'mag' in self.raw_data.columns:
            print("\n📊 Categorizing earthquakes by magnitude...")

            def categorize_magnitude(mag):
                if pd.isna(mag):
                    return 'Unknown'
                elif mag < 5.0:
                    return 'Small'
                elif 5.0 <= mag < 6.0:
                    return 'Moderate'
                elif 6.0 <= mag < 7.0:
                    return 'Strong'
                elif 7.0 <= mag < 8.0:
                    return 'Major'
                else:
                    return 'Great'

            self.raw_data['magnitude_category'] = self.raw_data['mag'].apply(categorize_magnitude)
            print("✅ Created 'magnitude_category' column")

        if 'depth' in self.raw_data.columns:
            print("\n🌊 Categorizing earthquake depth...")

            def categorize_depth(depth):
                if pd.isna(depth):
                    return 'Unknown'
                elif depth < 70:
                    return 'Shallow'
                elif 70 <= depth < 300:
                    return 'Intermediate'
                else:
                    return 'Deep'

            self.raw_data['depth_category'] = self.raw_data['depth'].apply(categorize_depth)
            print("✅ Created 'depth_category' column")

    def remove_duplicates(self):
        """Remove duplicate records"""
        if self.raw_data is None:
            print("⚠️ No data to process")
            return

        print("\n" + "="*80)
        print("🔄 REMOVING DUPLICATES")
        print("="*80)

        initial_count = len(self.raw_data)
        self.raw_data = self.raw_data.drop_duplicates()
        final_count = len(self.raw_data)
        duplicates_removed = initial_count - final_count

        print(f"\n📊 Results:")
        print(f"   - Initial records: {initial_count}")
        print(f"   - Final records: {final_count}")
        print(f"   - Duplicates removed: {duplicates_removed}")

    def standardize_columns(self):
        """Standardize column names"""
        if self.raw_data is None:
            print("⚠️ No data to process")
            return

        print("\n" + "="*80)
        print("📝 STANDARDIZING COLUMN NAMES")
        print("="*80)

        column_mapping = {
            'time': 'Timestamp',
            'mag': 'Magnitude',
            'latitude': 'Latitude',
            'longitude': 'Longitude',
            'depth': 'Depth'
        }

        existing_mapping = {k: v for k, v in column_mapping.items() if k in self.raw_data.columns}

        if existing_mapping:
            self.raw_data = self.raw_data.rename(columns=existing_mapping)
            print("✅ Standardized column names:")
            for old, new in existing_mapping.items():
                print(f"   - {old} → {new}")

    def save_processed_data(self, output_path='processed_earthquake_data.csv'):
        """Save processed data"""
        if self.raw_data is None:
            print("⚠️ No data to save")
            return

        print("\n" + "="*80)
        print("💾 SAVING DATA")
        print("="*80)

        try:
            self.processed_data = self.raw_data.copy()
            self.processed_data.to_csv(output_path, index=False)

            print(f"\n✅ Data saved successfully!")
            print(f"📁 File: {output_path}")
            print(f"📊 Records: {len(self.processed_data)}")
            print(f"📋 Columns: {len(self.processed_data.columns)}")

        except Exception as e:
            print(f"❌ Error saving file: {str(e)}")
```

### Expected result:
You should see: "Writing usgs_earthquake_preprocessing.py"

---

## STEP 5: Upload Your Data Files

### What to do:
- Click below the previous cell to create a new cell
- Copy the code below
- Paste it into the new cell
- Press **Shift + Enter** to run it
- A **"Choose Files"** button will appear
- Click it and select ALL 4 CSV files from your computer
- Wait for upload to complete (may take 5-10 minutes)

### 📋 COPY THIS CODE:

```python
from google.colab import files

print("📂 Please select your earthquake data files...")
print("Select all 4 CSV files:")
print("  - usgs_earthquake_data_2002_2011.csv")
print("  - usgs_earthquake_data_2011_2013.csv")
print("  - usgs_earthquake_data_2013_2015.csv")
print("  - usgs_earthquake_data_2015_2025.csv")
print("\nClick 'Choose Files' button below ⬇️")

uploaded = files.upload()

# Move files to data directory
for filename in uploaded.keys():
    os.rename(filename, f'data/{filename}')
    print(f"✅ Uploaded: {filename}")

print("\n✅ All files uploaded successfully!")
```

### Expected result:
- You'll see a "Choose Files" button
- After selecting files, you'll see upload progress
- Finally: "✅ All files uploaded successfully!"

**⏳ IMPORTANT: Wait for ALL files to upload before continuing**

---

## STEP 6: Verify Files Were Uploaded

### What to do:
- Click below the previous cell to create a new cell
- Copy the code below
- Paste it and run it (Shift + Enter)

### 📋 COPY THIS CODE:

```python
# Check uploaded files
print("📂 Files in data directory:")
!ls -lh data/

# Count files
import os
files_in_data = os.listdir('data')
print(f"\n✅ Total files: {len(files_in_data)}")

if len(files_in_data) == 4:
    print("✅ All 4 files are uploaded!")
else:
    print(f"⚠️ Expected 4 files, but found {len(files_in_data)}")
```

### Expected result:
You should see a list of your 4 CSV files with their sizes

---

## STEP 7: Process File 1 (2002-2011)

### What to do:
- Click below the previous cell to create a new cell
- Copy the code below
- Paste it and run it (Shift + Enter)
- Wait for processing to complete

### 📋 COPY THIS CODE:

```python
from usgs_earthquake_preprocessing import USGSEarthquakeProcessor

print("="*80)
print("PROCESSING FILE 1/4: 2002-2011 DATA")
print("="*80)

# Create processor
processor1 = USGSEarthquakeProcessor()

# Load data
processor1.load_data_from_file('data/usgs_earthquake_data_2002_2011.csv')

# Process
processor1.drop_columns(['dmin', 'magError', 'magNst'])
processor1.impute_missing_values(['nst', 'gap', 'horizontalError'], method='mean')
processor1.convert_time_format('time')
processor1.feature_engineering()
processor1.remove_duplicates()
processor1.standardize_columns()

# Save
processor1.save_processed_data('processed_2002_2011.csv')

print("\n✅ FILE 1/4 COMPLETE!")
```

### Expected result:
Lots of output showing the processing steps, ending with:
- "✅ Data saved successfully!"
- "✅ FILE 1/4 COMPLETE!"

**⏳ Wait for this to finish (may take 2-3 minutes)**

---

## STEP 8: Process File 2 (2011-2013)

### What to do:
- Click below the previous cell to create a new cell
- Copy the code below
- Paste it and run it (Shift + Enter)

### 📋 COPY THIS CODE:

```python
from usgs_earthquake_preprocessing import USGSEarthquakeProcessor

print("="*80)
print("PROCESSING FILE 2/4: 2011-2013 DATA")
print("="*80)

processor2 = USGSEarthquakeProcessor()
processor2.load_data_from_file('data/usgs_earthquake_data_2011_2013.csv')
processor2.drop_columns(['dmin', 'magError', 'magNst'])
processor2.impute_missing_values(['nst', 'gap', 'horizontalError'], method='mean')
processor2.convert_time_format('time')
processor2.feature_engineering()
processor2.remove_duplicates()
processor2.standardize_columns()
processor2.save_processed_data('processed_2011_2013.csv')

print("\n✅ FILE 2/4 COMPLETE!")
```

**⏳ Wait for this to finish**

---

## STEP 9: Process File 3 (2013-2015)

### What to do:
- Click below the previous cell to create a new cell
- Copy the code below
- Paste it and run it (Shift + Enter)

### 📋 COPY THIS CODE:

```python
from usgs_earthquake_preprocessing import USGSEarthquakeProcessor

print("="*80)
print("PROCESSING FILE 3/4: 2013-2015 DATA")
print("="*80)

processor3 = USGSEarthquakeProcessor()
processor3.load_data_from_file('data/usgs_earthquake_data_2013_2015.csv')
processor3.drop_columns(['dmin', 'magError', 'magNst'])
processor3.impute_missing_values(['nst', 'gap', 'horizontalError'], method='mean')
processor3.convert_time_format('time')
processor3.feature_engineering()
processor3.remove_duplicates()
processor3.standardize_columns()
processor3.save_processed_data('processed_2013_2015.csv')

print("\n✅ FILE 3/4 COMPLETE!")
```

**⏳ Wait for this to finish**

---

## STEP 10: Process File 4 (2015-2025)

### What to do:
- Click below the previous cell to create a new cell
- Copy the code below
- Paste it and run it (Shift + Enter)

### 📋 COPY THIS CODE:

```python
from usgs_earthquake_preprocessing import USGSEarthquakeProcessor

print("="*80)
print("PROCESSING FILE 4/4: 2015-2025 DATA")
print("="*80)

processor4 = USGSEarthquakeProcessor()
processor4.load_data_from_file('data/usgs_earthquake_data_2015_2025.csv')
processor4.drop_columns(['dmin', 'magError', 'magNst'])
processor4.impute_missing_values(['nst', 'gap', 'horizontalError'], method='mean')
processor4.convert_time_format('time')
processor4.feature_engineering()
processor4.remove_duplicates()
processor4.standardize_columns()
processor4.save_processed_data('processed_2015_2025.csv')

print("\n✅ FILE 4/4 COMPLETE!")
```

**⏳ Wait for this to finish (may take 3-5 minutes - this is the largest file)**

---

## STEP 11: Check All Processed Files

### What to do:
- Click below the previous cell to create a new cell
- Copy the code below
- Paste it and run it (Shift + Enter)

### 📋 COPY THIS CODE:

```python
print("📊 CHECKING PROCESSED FILES:")
print("="*80)

!ls -lh processed_*.csv

print("\n" + "="*80)

# Count lines in each file
import os
processed_files = [f for f in os.listdir('.') if f.startswith('processed_') and f.endswith('.csv')]

print(f"\n✅ Total processed files: {len(processed_files)}")

for filename in sorted(processed_files):
    # Read just to count rows
    df = pd.read_csv(filename)
    print(f"   {filename}: {len(df):,} records")

print("\n✅ ALL PROCESSING COMPLETE!")
```

### Expected result:
You should see 4 processed CSV files with their sizes and record counts

---

## STEP 12: Download Processed Files (Option A - Individual Files)

### What to do:
- Click below the previous cell to create a new cell
- Copy the code below
- Paste it and run it (Shift + Enter)
- Files will download to your computer one by one

### 📋 COPY THIS CODE:

```python
from google.colab import files

print("📥 DOWNLOADING PROCESSED FILES...")
print("="*80)

files_to_download = [
    'processed_2002_2011.csv',
    'processed_2011_2013.csv',
    'processed_2013_2015.csv',
    'processed_2015_2025.csv'
]

for filename in files_to_download:
    if os.path.exists(filename):
        print(f"\n📥 Downloading: {filename}...")
        files.download(filename)
        print(f"✅ Downloaded: {filename}")

print("\n✅ ALL FILES DOWNLOADED!")
print("Check your Downloads folder")
```

### Expected result:
Each file will download to your computer's Downloads folder

---

## STEP 13: Download as ZIP File (Option B - All Files Together)

**Alternative to Step 12** - Downloads all files in one ZIP file

### What to do:
- Click below to create a new cell
- Copy the code below
- Paste it and run it (Shift + Enter)
- One ZIP file will download

### 📋 COPY THIS CODE:

```python
from google.colab import files

print("📦 Creating ZIP archive...")

# Create ZIP file
!zip -r processed_earthquake_data.zip processed_*.csv

print("✅ ZIP file created!")
!ls -lh processed_earthquake_data.zip

# Download ZIP
print("\n📥 Downloading ZIP file...")
files.download('processed_earthquake_data.zip')

print("✅ DOWNLOAD COMPLETE!")
print("Check your Downloads folder for 'processed_earthquake_data.zip'")
```

### Expected result:
One ZIP file will download containing all 4 processed CSV files

---

## STEP 14: Quick Data Analysis (Optional)

Want to see your data? Copy and run this:

### 📋 COPY THIS CODE:

```python
# Load one processed file
df = pd.read_csv('processed_2002_2011.csv')

print("📊 DATA SUMMARY")
print("="*80)
print(f"Total records: {len(df):,}")
print(f"Total columns: {len(df.columns)}")
print(f"\nColumns: {list(df.columns)}")

print("\n" + "="*80)
print("First 5 rows:")
print("="*80)
df.head()
```

### 📋 COPY THIS CODE (Visualizations):

```python
import matplotlib.pyplot as plt

# Magnitude distribution
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
df['Magnitude'].hist(bins=50, edgecolor='black')
plt.xlabel('Magnitude')
plt.ylabel('Frequency')
plt.title('Magnitude Distribution')

plt.subplot(1, 2, 2)
df['magnitude_category'].value_counts().sort_index().plot(kind='bar')
plt.xlabel('Category')
plt.ylabel('Count')
plt.title('Earthquake Categories')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()
```

---

## Summary Checklist

After completing all steps, you should have:

- ✅ Installed packages (pandas, numpy, requests)
- ✅ Created preprocessing script
- ✅ Uploaded 4 original data files
- ✅ Processed all 4 files separately
- ✅ Downloaded 4 processed CSV files (or 1 ZIP file)

Each processed file has:
- ✅ 28 columns (including new features)
- ✅ No duplicates removed
- ✅ Missing values handled
- ✅ Time features (year, month, day, hour, etc.)
- ✅ Energy calculated from magnitude
- ✅ Magnitude categories (Small/Moderate/Strong/Major/Great)
- ✅ Depth categories (Shallow/Intermediate/Deep)

---

## Troubleshooting

### Problem: "No module named 'pandas'"
**Solution:** Go back to Step 2 and run it again

### Problem: "File not found"
**Solution:** Go back to Step 5 and upload files again

### Problem: Cell is running forever (spinning icon)
**Solution:**
- Wait 5-10 minutes (processing large files takes time)
- If still running after 15 minutes, click "Runtime" → "Interrupt execution"
- Then run the cell again

### Problem: "Runtime disconnected"
**Solution:**
- Click "Runtime" → "Run all" to restart from beginning
- All your code is saved, just re-run the cells

### Problem: Out of memory
**Solution:** You're trying to load too much at once
- Process files one at a time
- Don't skip between steps

---

## Quick Reference: Keyboard Shortcuts

- **Shift + Enter**: Run current cell and move to next
- **Ctrl/Cmd + Enter**: Run current cell, stay on same cell
- **Ctrl/Cmd + M B**: Add new cell below
- **Ctrl/Cmd + M A**: Add new cell above

---

## Need Help?

If something doesn't work:
1. Check that you copied the ENTIRE code block
2. Make sure previous steps completed successfully
3. Check for any red error messages
4. Try running the cell again

**Happy Data Processing! 🌍📊**
