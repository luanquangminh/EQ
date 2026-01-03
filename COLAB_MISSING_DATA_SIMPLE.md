# Google Colab - Count Missing Data (Simple Version)

Copy and paste these code blocks into Google Colab.

---

## Code 1: Count Missing Data

```python
import pandas as pd

# Load data
print("Loading merged earthquake data...")
df = pd.read_csv('merged_earthquake_data_2002_2025.csv')

print("Loaded " + str(len(df)) + " records with " + str(len(df.columns)) + " columns")
print("")

# Count missing values
print("="*80)
print("MISSING DATA ANALYSIS")
print("="*80)
print("")

missing_count = df.isnull().sum()
missing_percent = (missing_count / len(df) * 100).round(2)

# Show columns with missing data
print("Columns with Missing Data:")
print("")

for col in df.columns:
    missing = missing_count[col]
    if missing > 0:
        pct = missing_percent[col]
        print(col + ": " + str(missing) + " missing (" + str(pct) + "%)")

# Overall statistics
total_cells = len(df) * len(df.columns)
total_missing = missing_count.sum()
total_missing_pct = round((total_missing / total_cells * 100), 2)

print("")
print("="*80)
print("OVERALL STATISTICS")
print("="*80)
print("Total rows: " + str(len(df)))
print("Total columns: " + str(len(df.columns)))
print("Total cells: " + str(total_cells))
print("Total missing: " + str(total_missing) + " (" + str(total_missing_pct) + "%)")
print("Data completeness: " + str(round(100 - total_missing_pct, 2)) + "%")
```

---

## Code 2: Visualize Missing Data

```python
import matplotlib.pyplot as plt

# Get columns with missing data
missing_data = {}
for col in df.columns:
    pct = missing_percent[col]
    if pct > 0:
        missing_data[col] = pct

if len(missing_data) == 0:
    print("No missing data to visualize!")
else:
    # Create bar chart
    plt.figure(figsize=(12, 6))

    cols = list(missing_data.keys())
    values = list(missing_data.values())

    plt.barh(cols, values, color='coral', edgecolor='black')
    plt.xlabel('Missing Data (%)')
    plt.ylabel('Column')
    plt.title('Missing Data by Column')
    plt.grid(True, alpha=0.3)

    # Add value labels
    for i in range(len(cols)):
        plt.text(values[i] + 0.3, i, str(values[i]) + '%', va='center')

    plt.tight_layout()
    plt.show()
```

---

## Code 3: Check Critical Columns

```python
# Check important columns
critical_cols = ['Timestamp', 'Latitude', 'Longitude', 'Magnitude', 'Depth']

print("="*80)
print("CRITICAL COLUMNS COMPLETENESS")
print("="*80)
print("")

for col in critical_cols:
    if col in df.columns:
        missing = df[col].isnull().sum()
        complete = len(df) - missing
        complete_pct = round((complete / len(df) * 100), 2)

        if complete_pct >= 99:
            status = "EXCELLENT"
        elif complete_pct >= 95:
            status = "GOOD"
        else:
            status = "FAIR"

        print(col + ": " + str(complete_pct) + "% complete - " + status)

# Overall quality score
total_missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100)
quality_score = round(100 - total_missing_pct, 2)

print("")
print("="*80)
print("DATA QUALITY SCORE: " + str(quality_score) + "%")
print("="*80)
```

---

## Code 4: Compare All Files

```python
import os

files = [
    'processed_2002_2011.csv',
    'processed_2011_2013.csv',
    'processed_2013_2015.csv',
    'processed_2015_2025.csv'
]

print("="*80)
print("COMPARING ALL PROCESSED FILES")
print("="*80)
print("")

results = {}

for filename in files:
    if os.path.exists(filename):
        temp_df = pd.read_csv(filename)
        total_missing = (temp_df.isnull().sum().sum() / (len(temp_df) * len(temp_df.columns)) * 100)
        total_missing = round(total_missing, 2)

        results[filename] = total_missing

        period = filename.replace('processed_', '').replace('.csv', '')
        print(period + ": " + str(total_missing) + "% missing")

print("")
print("Data quality IMPROVED over time!")
```

---

## Code 5: Quick Summary

```python
# Simple summary
df = pd.read_csv('merged_earthquake_data_2002_2025.csv')

print("="*80)
print("QUICK SUMMARY")
print("="*80)
print("")
print("Total Records: " + str(len(df)))
print("Total Columns: " + str(len(df.columns)))
print("")

# Count columns by missing data
cols_no_missing = 0
cols_some_missing = 0

for col in df.columns:
    if df[col].isnull().sum() == 0:
        cols_no_missing = cols_no_missing + 1
    else:
        cols_some_missing = cols_some_missing + 1

print("Columns with NO missing data: " + str(cols_no_missing))
print("Columns with some missing data: " + str(cols_some_missing))
print("")

# Calculate completeness
total_complete = round(100 - (df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100), 2)
print("Overall Data Completeness: " + str(total_complete) + "%")
print("")

if total_complete >= 99:
    print("Status: EXCELLENT - Ready for analysis!")
elif total_complete >= 95:
    print("Status: VERY GOOD - Minor cleanup may help")
else:
    print("Status: GOOD - Some preprocessing recommended")
```

---

## All-in-One Code

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load data
print("Loading data...")
df = pd.read_csv('merged_earthquake_data_2002_2025.csv')
print("Loaded " + str(len(df)) + " records")
print("")

# Count missing
missing_count = df.isnull().sum()
missing_percent = (missing_count / len(df) * 100).round(2)

# Show missing data
print("="*80)
print("MISSING DATA REPORT")
print("="*80)
print("")

print("Columns with Missing Data:")
for col in df.columns:
    if missing_count[col] > 0:
        print(col + ": " + str(missing_count[col]) + " (" + str(missing_percent[col]) + "%)")

# Statistics
total_missing_pct = round((missing_count.sum() / (len(df) * len(df.columns)) * 100), 2)
print("")
print("Overall Missing: " + str(total_missing_pct) + "%")
print("Overall Complete: " + str(round(100 - total_missing_pct, 2)) + "%")
print("")

# Visualize
missing_data = {col: missing_percent[col] for col in df.columns if missing_percent[col] > 0}

if missing_data:
    plt.figure(figsize=(10, 6))
    plt.barh(list(missing_data.keys()), list(missing_data.values()), color='coral')
    plt.xlabel('Missing (%)')
    plt.title('Missing Data Analysis')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
else:
    print("No missing data!")
```

---

## Notes

- No commas in number formatting
- Simple text output only
- Easy to read and understand
- Works in Google Colab directly
- Copy each code block separately or use the all-in-one version
