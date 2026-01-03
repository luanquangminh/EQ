import pandas as pd

# Load the data
print("Loading earthquake data...")
df = pd.read_csv('merged_earthquake_data_2002_2025.csv')
print(f"Original records: {len(df):,}\n")

print("="*80)
print("CLEANING DATA")
print("="*80)

# Identify invalid records
depth_mask = df['Depth'] < 0
lat_mask = (df['Latitude'] < -90) | (df['Latitude'] > 90)
lon_mask = (df['Longitude'] < -180) | (df['Longitude'] > 180)

# Combined invalid mask
invalid_mask = depth_mask | lat_mask | lon_mask

# Count invalid records
negative_depths = depth_mask.sum()
invalid_lat = lat_mask.sum()
invalid_lon = lon_mask.sum()
total_invalid = invalid_mask.sum()

print(f"\nInvalid records found:")
print(f"  - Negative depth: {negative_depths:,}")
print(f"  - Invalid latitude: {invalid_lat:,}")
print(f"  - Invalid longitude: {invalid_lon:,}")
print(f"  - Total invalid: {total_invalid:,}")

# Create clean dataset (keep only valid records)
df_clean = df[~invalid_mask].copy()

print(f"\nCleaned records: {len(df_clean):,}")
print(f"Removed: {total_invalid:,} ({(total_invalid/len(df)*100):.2f}%)")
print(f"Retained: {len(df_clean):,} ({(len(df_clean)/len(df)*100):.2f}%)")

# Save cleaned data
output_file = 'final_earthquake_data_2002_2025.csv'
print(f"\nSaving cleaned data to {output_file}...")
df_clean.to_csv(output_file, index=False)

print("\n" + "="*80)
print("CLEANING COMPLETE")
print("="*80)
print(f"[OK] Saved {len(df_clean):,} valid records to: {output_file}")
print(f"[OK] Data quality: {(len(df_clean)/len(df)*100):.2f}% retained")

# Verify the cleaned data
print("\n" + "="*80)
print("VERIFICATION")
print("="*80)
print(f"Checking cleaned data has no invalid values...")

verify_depth = (df_clean['Depth'] < 0).sum()
verify_lat = ((df_clean['Latitude'] < -90) | (df_clean['Latitude'] > 90)).sum()
verify_lon = ((df_clean['Longitude'] < -180) | (df_clean['Longitude'] > 180)).sum()

if verify_depth == 0 and verify_lat == 0 and verify_lon == 0:
    print("[OK] All checks passed - no invalid values in cleaned dataset")
else:
    print(f"WARNING: Found issues in cleaned data:")
    print(f"   Negative depth: {verify_depth}")
    print(f"   Invalid latitude: {verify_lat}")
    print(f"   Invalid longitude: {verify_lon}")

print("\n" + "="*80)
