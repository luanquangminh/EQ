"""
Process Each USGS Earthquake Data File Separately
Creates individual preprocessed files for each input file
"""

import pandas as pd
import os
from usgs_earthquake_preprocessing import USGSEarthquakeProcessor

def process_individual_files():
    """
    Process each earthquake data file separately
    """
    print("="*80)
    print("🌍 PROCESSING EARTHQUAKE DATA FILES INDIVIDUALLY")
    print("="*80)

    # Define data directory and files
    data_dir = 'data'
    data_files = [
        'usgs_earthquake_data_2002_2011.csv',
        'usgs_earthquake_data_2011_2013.csv',
        'usgs_earthquake_data_2013_2015.csv',
        'usgs_earthquake_data_2015_2025.csv'
    ]

    # Track processing results
    results = []

    # Process each file
    for i, filename in enumerate(data_files, 1):
        filepath = os.path.join(data_dir, filename)

        # Create output filename
        base_name = filename.replace('usgs_earthquake_data_', 'processed_')
        output_file = base_name

        print("\n" + "="*80)
        print(f"📂 PROCESSING FILE {i}/{len(data_files)}")
        print("="*80)
        print(f"Input:  {filename}")
        print(f"Output: {output_file}")
        print("-" * 80)

        if not os.path.exists(filepath):
            print(f"⚠️ File not found: {filename}")
            results.append({
                'file': filename,
                'status': 'NOT FOUND',
                'records': 0,
                'output': None
            })
            continue

        try:
            # Create new processor for each file
            processor = USGSEarthquakeProcessor()

            # Load data
            print(f"\n📥 Loading data from {filename}...")
            processor.load_data_from_file(filepath)

            if processor.raw_data is None:
                print(f"❌ Failed to load data from {filename}")
                results.append({
                    'file': filename,
                    'status': 'LOAD FAILED',
                    'records': 0,
                    'output': None
                })
                continue

            initial_records = len(processor.raw_data)
            print(f"✅ Loaded {initial_records:,} records")

            # Preprocessing steps
            print("\n🔧 Step 1: Dropping columns with high missing values...")
            processor.drop_columns(['dmin', 'magError', 'magNst'])

            print("\n🔧 Step 2: Imputing missing values...")
            processor.impute_missing_values(['nst', 'gap', 'horizontalError'], method='mean')

            print("\n🔧 Step 3: Converting time format...")
            processor.convert_time_format('time')

            print("\n🔧 Step 4: Feature engineering...")
            processor.feature_engineering()

            print("\n🔧 Step 5: Removing duplicates...")
            processor.remove_duplicates()

            print("\n🔧 Step 6: Standardizing column names...")
            processor.standardize_columns()

            final_records = len(processor.raw_data)

            # Save processed data
            print(f"\n💾 Saving processed data to {output_file}...")
            processor.save_processed_data(output_file)

            # Get statistics
            mag_stats = {
                'min': processor.raw_data['Magnitude'].min() if 'Magnitude' in processor.raw_data.columns else None,
                'max': processor.raw_data['Magnitude'].max() if 'Magnitude' in processor.raw_data.columns else None,
                'mean': processor.raw_data['Magnitude'].mean() if 'Magnitude' in processor.raw_data.columns else None
            }

            print("\n" + "-" * 80)
            print("📊 PROCESSING SUMMARY:")
            print(f"   ✅ Initial records:    {initial_records:,}")
            print(f"   ✅ Final records:      {final_records:,}")
            print(f"   ✅ Duplicates removed: {initial_records - final_records:,}")
            print(f"   ✅ Columns:            {len(processor.raw_data.columns)}")
            if mag_stats['mean']:
                print(f"   ✅ Magnitude range:    {mag_stats['min']:.2f} - {mag_stats['max']:.2f} (avg: {mag_stats['mean']:.2f})")

            # Get magnitude distribution
            if 'magnitude_category' in processor.raw_data.columns:
                print("\n   📈 Magnitude Distribution:")
                mag_dist = processor.raw_data['magnitude_category'].value_counts().sort_index()
                for category, count in mag_dist.items():
                    pct = (count / final_records * 100)
                    print(f"      {category:12s}: {count:8,} ({pct:5.2f}%)")

            # Get depth distribution
            if 'depth_category' in processor.raw_data.columns:
                print("\n   🌊 Depth Distribution:")
                depth_dist = processor.raw_data['depth_category'].value_counts().sort_index()
                for category, count in depth_dist.items():
                    pct = (count / final_records * 100)
                    print(f"      {category:12s}: {count:8,} ({pct:5.2f}%)")

            results.append({
                'file': filename,
                'status': 'SUCCESS',
                'initial_records': initial_records,
                'final_records': final_records,
                'duplicates_removed': initial_records - final_records,
                'output': output_file
            })

            print(f"\n✅ Successfully processed {filename}")

        except Exception as e:
            print(f"\n❌ Error processing {filename}: {str(e)}")
            import traceback
            traceback.print_exc()
            results.append({
                'file': filename,
                'status': 'ERROR',
                'records': 0,
                'output': None,
                'error': str(e)
            })

    # Final summary
    print("\n" + "="*80)
    print("🎉 BATCH PROCESSING COMPLETE")
    print("="*80)
    print(f"\nProcessed {len(data_files)} files:")
    print("\n" + "-" * 80)

    for idx, result in enumerate(results, 1):
        print(f"\n[{idx}] {result['file']}")
        print(f"    Status: {result['status']}")
        if result['status'] == 'SUCCESS':
            print(f"    Input records:  {result['initial_records']:,}")
            print(f"    Output records: {result['final_records']:,}")
            print(f"    Duplicates:     {result['duplicates_removed']:,}")
            print(f"    Output file:    {result['output']}")
        elif result['status'] == 'ERROR':
            print(f"    Error: {result.get('error', 'Unknown error')}")

    # Summary statistics
    successful = sum(1 for r in results if r['status'] == 'SUCCESS')
    failed = len(results) - successful

    print("\n" + "="*80)
    print(f"✅ Successful: {successful}/{len(results)}")
    print(f"❌ Failed:     {failed}/{len(results)}")

    if successful > 0:
        total_initial = sum(r.get('initial_records', 0) for r in results if r['status'] == 'SUCCESS')
        total_final = sum(r.get('final_records', 0) for r in results if r['status'] == 'SUCCESS')
        total_duplicates = sum(r.get('duplicates_removed', 0) for r in results if r['status'] == 'SUCCESS')

        print(f"\n📊 TOTAL STATISTICS:")
        print(f"   Total input records:    {total_initial:,}")
        print(f"   Total output records:   {total_final:,}")
        print(f"   Total duplicates removed: {total_duplicates:,}")

    print("\n" + "="*80)
    print("✨ All individual files have been processed!")
    print("="*80)

if __name__ == "__main__":
    process_individual_files()
