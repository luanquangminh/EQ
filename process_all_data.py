"""
Process All USGS Earthquake Data Files
Processes all earthquake data files in the data/ directory and combines them into one dataset
"""

import pandas as pd
import os
from usgs_earthquake_preprocessing import USGSEarthquakeProcessor

def process_all_earthquake_data():
    """
    Process all earthquake data files from data/ directory
    """
    print("="*80)
    print("🌍 PROCESSING ALL USGS EARTHQUAKE DATA FILES")
    print("="*80)

    # Define data directory and files
    data_dir = 'data'
    data_files = [
        'usgs_earthquake_data_2002_2011.csv',
        'usgs_earthquake_data_2011_2013.csv',
        'usgs_earthquake_data_2013_2015.csv',
        'usgs_earthquake_data_2015_2025.csv'
    ]

    # List to store all dataframes
    all_dataframes = []

    print("\n📂 STEP 1: Loading all data files...")
    print("-" * 80)

    # Load each file
    for i, filename in enumerate(data_files, 1):
        filepath = os.path.join(data_dir, filename)

        if os.path.exists(filepath):
            print(f"\n[{i}/{len(data_files)}] Loading: {filename}")
            try:
                df = pd.read_csv(filepath)
                print(f"   ✅ Loaded {len(df):,} records")
                all_dataframes.append(df)
            except Exception as e:
                print(f"   ❌ Error loading file: {str(e)}")
        else:
            print(f"\n[{i}/{len(data_files)}] ⚠️ File not found: {filename}")

    if not all_dataframes:
        print("\n❌ No data files were loaded. Exiting.")
        return

    # Combine all dataframes
    print("\n" + "="*80)
    print("🔄 STEP 2: Combining all datasets...")
    print("-" * 80)

    combined_df = pd.concat(all_dataframes, ignore_index=True)
    print(f"✅ Combined dataset size: {len(combined_df):,} records")
    print(f"✅ Date range: {combined_df['time'].min()} to {combined_df['time'].max()}")

    # Create processor and assign combined data
    print("\n" + "="*80)
    print("⚙️  STEP 3: Preprocessing combined dataset...")
    print("-" * 80)

    processor = USGSEarthquakeProcessor()
    processor.raw_data = combined_df

    # Run preprocessing steps
    print("\n📊 Exploring initial data...")
    processor.explore_data()

    print("\n🗑️  Dropping columns with too many missing values...")
    processor.drop_columns(['dmin', 'magError', 'magNst'])

    print("\n🔧 Imputing missing values...")
    processor.impute_missing_values(['nst', 'gap', 'horizontalError'], method='mean')

    print("\n🕐 Converting time format...")
    processor.convert_time_format('time')

    print("\n⚙️  Performing feature engineering...")
    processor.feature_engineering()

    print("\n🔄 Removing duplicates...")
    processor.remove_duplicates()

    print("\n📝 Standardizing column names...")
    processor.standardize_columns()

    print("\n📊 Getting final data summary...")
    processor.get_data_summary()

    # Save processed data
    print("\n" + "="*80)
    print("💾 STEP 4: Saving processed data...")
    print("-" * 80)

    output_file = 'processed_earthquake_data_2002_2025.csv'
    processor.save_processed_data(output_file)

    # Additional statistics
    print("\n" + "="*80)
    print("📈 FINAL STATISTICS")
    print("="*80)

    if 'Magnitude' in processor.raw_data.columns:
        print("\n🔍 Magnitude Distribution:")
        if 'magnitude_category' in processor.raw_data.columns:
            mag_dist = processor.raw_data['magnitude_category'].value_counts().sort_index()
            for category, count in mag_dist.items():
                pct = (count / len(processor.raw_data) * 100)
                print(f"   {category:15s}: {count:7,} ({pct:5.2f}%)")

    if 'Depth' in processor.raw_data.columns:
        print("\n🌊 Depth Distribution:")
        if 'depth_category' in processor.raw_data.columns:
            depth_dist = processor.raw_data['depth_category'].value_counts().sort_index()
            for category, count in depth_dist.items():
                pct = (count / len(processor.raw_data) * 100)
                print(f"   {category:15s}: {count:7,} ({pct:5.2f}%)")

    if 'year' in processor.raw_data.columns:
        print("\n📅 Yearly Distribution:")
        yearly_dist = processor.raw_data['year'].value_counts().sort_index()
        for year, count in yearly_dist.items():
            print(f"   {year}: {count:7,} earthquakes")

    print("\n" + "="*80)
    print("🎉 PROCESSING COMPLETE!")
    print("="*80)
    print(f"\n✅ Processed data saved to: {output_file}")
    print(f"✅ Total records: {len(processor.raw_data):,}")
    print(f"✅ Total columns: {len(processor.raw_data.columns)}")
    print("\n" + "="*80)

if __name__ == "__main__":
    process_all_earthquake_data()
