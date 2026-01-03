import pandas as pd

# Load the data
print("Loading earthquake data...")
df = pd.read_csv('merged_earthquake_data_2002_2025.csv')
print(f"Total records: {len(df):,}\n")

print("="*80)
print("DATA VALIDATION CHECKS")
print("="*80)

# Check 1: Negative depth values
print("\n1. CHECKING FOR NEGATIVE DEPTH VALUES")
print("-"*80)
depth_mask = df['Depth'] < 0
negative_depths = df[depth_mask]

if len(negative_depths) > 0:
    print(f"WARNING: Found {len(negative_depths)} earthquakes with negative depth:")
    print(negative_depths[['Timestamp', 'Latitude', 'Longitude', 'Depth', 'Magnitude']].to_string(index=False))
else:
    print("[OK] No negative depth values found")

# Check 2: Out-of-range latitude values
print("\n\n2. CHECKING FOR INVALID LATITUDE VALUES")
print("-"*80)
lat_mask = (df['Latitude'] < -90) | (df['Latitude'] > 90)
invalid_lat = df[lat_mask]

if len(invalid_lat) > 0:
    print(f"WARNING: Found {len(invalid_lat)} earthquakes with invalid latitude:")
    print(invalid_lat[['Timestamp', 'Latitude', 'Longitude', 'Depth', 'Magnitude']].to_string(index=False))
else:
    print("[OK] No invalid latitude values found")

# Check 3: Out-of-range longitude values
print("\n\n3. CHECKING FOR INVALID LONGITUDE VALUES")
print("-"*80)
lon_mask = (df['Longitude'] < -180) | (df['Longitude'] > 180)
invalid_lon = df[lon_mask]

if len(invalid_lon) > 0:
    print(f"WARNING: Found {len(invalid_lon)} earthquakes with invalid longitude:")
    print(invalid_lon[['Timestamp', 'Latitude', 'Longitude', 'Depth', 'Magnitude']].to_string(index=False))
else:
    print("[OK] No invalid longitude values found")

# Check 4: Combined invalid coordinates
print("\n\n4. CHECKING FOR ANY INVALID COORDINATES")
print("-"*80)
coord_mask = lat_mask | lon_mask
invalid_coords = df[coord_mask]

if len(invalid_coords) > 0:
    print(f"WARNING: Found {len(invalid_coords)} earthquakes with invalid coordinates:")
    print(invalid_coords[['Timestamp', 'Latitude', 'Longitude', 'Depth', 'Magnitude']].to_string(index=False))
else:
    print("[OK] No invalid coordinate values found")

# Summary
print("\n\n" + "="*80)
print("VALIDATION SUMMARY")
print("="*80)
total_invalid = len(negative_depths) + len(invalid_coords)
print(f"Total records checked: {len(df):,}")
print(f"Records with negative depth: {len(negative_depths)}")
print(f"Records with invalid latitude: {len(invalid_lat)}")
print(f"Records with invalid longitude: {len(invalid_lon)}")
print(f"Total invalid records: {total_invalid}")
print(f"Data validity: {((len(df) - total_invalid) / len(df) * 100):.2f}%")
print("="*80)
