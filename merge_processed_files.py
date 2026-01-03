"""
Merge All Processed Earthquake Data Files
Combines the 4 processed CSV files into one complete dataset
"""

import pandas as pd
import os

def merge_processed_files():
    """
    Merge all processed earthquake data files into one
    """
    print("="*80)
    print(" MERGING PROCESSED EARTHQUAKE DATA FILES")
    print("="*80)

    # Define the processed files to merge
    processed_files = [
        'processed_2002_2011.csv',
        'processed_2011_2013.csv',
        'processed_2013_2015.csv',
        'processed_2015_2025.csv'
    ]

    # List to store all dataframes
    all_dataframes = []

    print("\n STEP 1: Loading processed files...")
    print("-" * 80)

    # Load each file
    for i, filename in enumerate(processed_files, 1):
        if os.path.exists(filename):
            print(f"\n[{i}/4] Loading: {filename}")
            try:
                df = pd.read_csv(filename)
                print(f"    Loaded {len(df):,} records")
                print(f"    Columns: {len(df.columns)}")

                # Show date range (use flexible parsing)
                if 'Timestamp' in df.columns:
                    try:
                        df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='mixed', utc=True)
                        print(f"    Date range: {df['Timestamp'].min()} to {df['Timestamp'].max()}")
                    except:
                        print(f"    Could not parse timestamps for date range")

                all_dataframes.append(df)
            except Exception as e:
                print(f"    Error loading file: {str(e)}")
        else:
            print(f"\n[{i}/4]  File not found: {filename}")

    if not all_dataframes:
        print("\n No files were loaded. Cannot merge.")
        return

    # Check if all files have the same columns
    print("\n" + "="*80)
    print(" STEP 2: Verifying column compatibility...")
    print("-" * 80)

    first_columns = set(all_dataframes[0].columns)
    all_compatible = True

    for i, df in enumerate(all_dataframes[1:], start=2):
        current_columns = set(df.columns)
        if current_columns != first_columns:
            print(f"\n File {i} has different columns:")
            missing = first_columns - current_columns
            extra = current_columns - first_columns
            if missing:
                print(f"   Missing: {missing}")
            if extra:
                print(f"   Extra: {extra}")
            all_compatible = False

    if all_compatible:
        print("\n All files have compatible columns!")
    else:
        print("\n Warning: Files have different columns. Proceeding with merge...")

    # Merge all dataframes
    print("\n" + "="*80)
    print(" STEP 3: Merging dataframes...")
    print("-" * 80)

    merged_df = pd.concat(all_dataframes, ignore_index=True)
    print(f"\n Merged successfully!")
    print(f"   Total records: {len(merged_df):,}")
    print(f"   Total columns: {len(merged_df.columns)}")

    # Check for overlapping data
    print("\n" + "="*80)
    print(" STEP 4: Checking for duplicates...")
    print("-" * 80)

    initial_count = len(merged_df)
    merged_df = merged_df.drop_duplicates()
    final_count = len(merged_df)
    duplicates = initial_count - final_count

    print(f"\n   Initial records: {initial_count:,}")
    print(f"   After removing duplicates: {final_count:,}")
    print(f"   Duplicates removed: {duplicates:,}")

    if duplicates > 0:
        print(f"\n Found {duplicates:,} duplicate records (likely from overlapping date ranges)")
        print("   These have been removed from the merged file.")
    else:
        print("\n No duplicate records found!")

    # Sort by timestamp
    print("\n" + "="*80)
    print(" STEP 5: Sorting by timestamp...")
    print("-" * 80)

    if 'Timestamp' in merged_df.columns:
        try:
            # Ensure timestamp is in datetime format
            if merged_df['Timestamp'].dtype == 'object':
                merged_df['Timestamp'] = pd.to_datetime(merged_df['Timestamp'], format='mixed', utc=True)

            merged_df = merged_df.sort_values('Timestamp').reset_index(drop=True)
            print(f"\n Sorted by Timestamp")
            print(f"   Date range: {merged_df['Timestamp'].min()} to {merged_df['Timestamp'].max()}")
        except Exception as e:
            print(f"\n Could not sort by timestamp: {str(e)}")

    # Display statistics
    print("\n" + "="*80)
    print(" STEP 6: Merged data statistics...")
    print("-" * 80)

    if 'Magnitude' in merged_df.columns:
        print(f"\n Magnitude Statistics:")
        print(f"   Min: {merged_df['Magnitude'].min():.2f}")
        print(f"   Max: {merged_df['Magnitude'].max():.2f}")
        print(f"   Mean: {merged_df['Magnitude'].mean():.2f}")
        print(f"   Median: {merged_df['Magnitude'].median():.2f}")

    if 'magnitude_category' in merged_df.columns:
        print(f"\n Magnitude Distribution:")
        mag_dist = merged_df['magnitude_category'].value_counts().sort_index()
        for category, count in mag_dist.items():
            pct = (count / len(merged_df) * 100)
            print(f"   {category:12s}: {count:8,} ({pct:5.2f}%)")

    if 'depth_category' in merged_df.columns:
        print(f"\n Depth Distribution:")
        depth_dist = merged_df['depth_category'].value_counts().sort_index()
        for category, count in depth_dist.items():
            pct = (count / len(merged_df) * 100)
            print(f"   {category:12s}: {count:8,} ({pct:5.2f}%)")

    if 'year' in merged_df.columns:
        print(f"\n Yearly Distribution:")
        yearly_dist = merged_df['year'].value_counts().sort_index()
        for year, count in yearly_dist.head(5).items():
            print(f"   {year}: {count:7,} earthquakes")
        if len(yearly_dist) > 5:
            print(f"   ... ({len(yearly_dist) - 5} more years)")
            for year, count in yearly_dist.tail(5).items():
                print(f"   {year}: {count:7,} earthquakes")

    # Save merged file
    print("\n" + "="*80)
    print(" STEP 7: Saving merged file...")
    print("-" * 80)

    output_file = 'merged_earthquake_data_2002_2025.csv'

    try:
        merged_df.to_csv(output_file, index=False)

        # Get file size
        file_size = os.path.getsize(output_file)
        size_mb = file_size / (1024 * 1024)

        print(f"\n Merged file saved successfully!")
        print(f"   File: {output_file}")
        print(f"   Records: {len(merged_df):,}")
        print(f"   Columns: {len(merged_df.columns)}")
        print(f"   Size: {size_mb:.2f} MB")

    except Exception as e:
        print(f"\n Error saving file: {str(e)}")
        return

    # Final summary
    print("\n" + "="*80)
    print(" MERGE COMPLETE!")
    print("="*80)

    print(f"\n Summary:")
    print(f"   Input files: {len(processed_files)}")
    print(f"   Successfully loaded: {len(all_dataframes)}")
    print(f"   Total records (before dedup): {initial_count:,}")
    print(f"   Total records (after dedup): {final_count:,}")
    print(f"   Duplicates removed: {duplicates:,}")
    print(f"   Output file: {output_file}")
    print(f"   File size: {size_mb:.2f} MB")
    print("="*80 + "\n")

if __name__ == "__main__":
    merge_processed_files()
