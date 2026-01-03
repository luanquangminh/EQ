"""
Count Missing Data in Earthquake Files
Analyzes missing values in processed and raw earthquake data
"""

import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns

def count_missing_data(file_path):
    """
    Count and display missing data statistics for a single file

    Parameters:
    -----------
    file_path : str
        Path to the CSV file
    """
    print("="*80)
    print(f" MISSING DATA ANALYSIS: {os.path.basename(file_path)}")
    print("="*80)

    # Check if file exists
    if not os.path.exists(file_path):
        print(f" File not found: {file_path}")
        return None

    # Load data
    print(f"\n Loading file...")
    try:
        df = pd.read_csv(file_path)
        print(f" Loaded {len(df):,} records with {len(df.columns)} columns")
    except Exception as e:
        print(f" Error loading file: {str(e)}")
        return None

    # Count missing values
    print("\n" + "-"*80)
    print(" MISSING DATA SUMMARY")
    print("-"*80)

    missing_count = df.isnull().sum()
    missing_percent = (missing_count / len(df) * 100).round(2)

    # Create summary dataframe
    missing_df = pd.DataFrame({
        'Column': missing_count.index,
        'Missing Count': missing_count.values,
        'Missing %': missing_percent.values,
        'Non-Missing': len(df) - missing_count.values,
        'Total': len(df)
    })

    # Sort by missing percentage (descending)
    missing_df = missing_df.sort_values('Missing %', ascending=False)

    # Display all columns
    print(f"\n Detailed Missing Data Report:")
    print(f"\n{missing_df.to_string(index=False)}")

    # Summary statistics
    total_cells = len(df) * len(df.columns)
    total_missing = missing_count.sum()
    total_missing_pct = (total_missing / total_cells * 100).round(2)

    print("\n" + "-"*80)
    print("OVERALL STATISTICS")
    print("-"*80)
    print(f"Total rows: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Total cells: {total_cells:,}")
    print(f"Total missing cells: {total_missing:,} ({total_missing_pct}%)")
    print(f"Total non-missing cells: {total_cells - total_missing:,} ({100 - total_missing_pct:.2f}%)")

    # Columns with missing data
    cols_with_missing = missing_df[missing_df['Missing Count'] > 0]
    print(f"\nColumns with missing data: {len(cols_with_missing)}/{len(df.columns)}")
    print(f"Columns with NO missing data: {len(df.columns) - len(cols_with_missing)}/{len(df.columns)}")

    # High missing data (>50%)
    high_missing = missing_df[missing_df['Missing %'] > 50]
    if len(high_missing) > 0:
        print(f"\n  Columns with >50% missing data: {len(high_missing)}")
        for _, row in high_missing.iterrows():
            print(f"   - {row['Column']}: {row['Missing %']}%")

    return missing_df


def count_missing_multiple_files(file_list):
    """
    Count missing data across multiple files

    Parameters:
    -----------
    file_list : list
        List of file paths to analyze
    """
    print("\n" + "="*80)
    print("COMPARING MISSING DATA ACROSS MULTIPLE FILES")
    print("="*80)

    all_results = {}

    for file_path in file_list:
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            missing_count = df.isnull().sum()
            missing_percent = (missing_count / len(df) * 100).round(2)

            all_results[os.path.basename(file_path)] = {
                'rows': len(df),
                'missing_pct': missing_percent
            }

    # Compare missing percentages across files
    if all_results:
        print("\nMissing Data Comparison by Column:\n")

        # Get all columns
        all_columns = set()
        for result in all_results.values():
            all_columns.update(result['missing_pct'].index)

        # Create comparison table
        comparison = pd.DataFrame()
        for filename, data in all_results.items():
            comparison[filename] = data['missing_pct']

        print(comparison.to_string())

        print("\n" + "-"*80)
        print("Summary:")
        for filename, data in all_results.items():
            total_missing_pct = data['missing_pct'].mean()
            print(f"  {filename}: {total_missing_pct:.2f}% avg missing across all columns")


def visualize_missing_data(file_path, save_plot=True):
    """
    Create visualizations of missing data

    Parameters:
    -----------
    file_path : str
        Path to the CSV file
    save_plot : bool
        Whether to save the plot to file
    """
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    # Load data
    df = pd.read_csv(file_path)

    # Calculate missing data
    missing_count = df.isnull().sum()
    missing_percent = (missing_count / len(df) * 100).round(2)

    # Filter to only columns with missing data
    missing_data = missing_percent[missing_percent > 0].sort_values(ascending=False)

    if len(missing_data) == 0:
        print(" No missing data to visualize!")
        return

    # Create visualization
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Plot 1: Bar chart of missing percentages
    ax1 = axes[0]
    missing_data.plot(kind='barh', ax=ax1, color='coral', edgecolor='black')
    ax1.set_xlabel('Missing Data (%)')
    ax1.set_ylabel('Column')
    ax1.set_title(f'Missing Data by Column - {os.path.basename(file_path)}')
    ax1.grid(True, alpha=0.3)

    # Add percentage labels
    for i, v in enumerate(missing_data.values):
        ax1.text(v + 0.5, i, f'{v:.1f}%', va='center')

    # Plot 2: Heatmap showing first 100 rows
    ax2 = axes[1]

    # Select columns with missing data
    cols_with_missing = missing_data.index.tolist()
    sample_size = min(100, len(df))

    # Create binary matrix (1 = missing, 0 = not missing)
    missing_matrix = df[cols_with_missing].head(sample_size).isnull().astype(int)

    sns.heatmap(missing_matrix.T, cmap='RdYlGn_r', cbar_kws={'label': 'Missing (1) / Present (0)'},
                ax=ax2, yticklabels=cols_with_missing)
    ax2.set_xlabel('Row Index (first 100 rows)')
    ax2.set_ylabel('Column')
    ax2.set_title('Missing Data Pattern (First 100 Rows)')

    plt.tight_layout()

    if save_plot:
        output_file = file_path.replace('.csv', '_missing_data_plot.png')
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"\n Plot saved to: {output_file}")

    plt.show()


def main():
    """
    Main function - analyze missing data in all available files
    """
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║           EARTHQUAKE DATA - MISSING DATA ANALYZER                ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)

    # Define files to check
    files_to_check = [
        # Processed files
        'processed_2002_2011.csv',
        'processed_2011_2013.csv',
        'processed_2013_2015.csv',
        'processed_2015_2025.csv',
        'merged_earthquake_data_2002_2025.csv',

        # Raw files
        'data/usgs_earthquake_data_2002_2011.csv',
        'data/usgs_earthquake_data_2011_2013.csv',
        'data/usgs_earthquake_data_2013_2015.csv',
        'data/usgs_earthquake_data_2015_2025.csv',
    ]

    # Check which files exist
    existing_files = [f for f in files_to_check if os.path.exists(f)]

    if not existing_files:
        print("No earthquake data files found!")
        print("\nExpected files:")
        for f in files_to_check:
            print(f"  - {f}")
        return

    print(f"Found {len(existing_files)} files to analyze\n")

    # Analyze each file
    all_missing_data = {}

    for file_path in existing_files:
        missing_df = count_missing_data(file_path)
        if missing_df is not None:
            all_missing_data[file_path] = missing_df
        print("\n")

    # Compare processed files if available
    processed_files = [f for f in existing_files if f.startswith('processed_')]
    if len(processed_files) > 1:
        count_missing_multiple_files(processed_files)

    # Ask if user wants to visualize
    print("\n" + "="*80)
    print("Would you like to create visualizations? (This will show plots)")
    print("="*80)

    # Auto-visualize the merged file if it exists
    if 'merged_earthquake_data_2002_2025.csv' in existing_files:
        print("\nCreating visualization for merged file...")
        visualize_missing_data('merged_earthquake_data_2002_2025.csv', save_plot=True)
    elif processed_files:
        print(f"\nCreating visualization for {processed_files[0]}...")
        visualize_missing_data(processed_files[0], save_plot=True)

    print("\n" + "="*80)
    print(" ANALYSIS COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
