import pandas as pd

# Check original file
print("Checking merged_earthquake_data_2002_2025.csv...")
df_original = pd.read_csv('merged_earthquake_data_2002_2025.csv')
negative_depth_original = (df_original['Depth'] < 0).sum()
print(f"Rows with Depth < 0: {negative_depth_original:,}")
print(f"Total rows: {len(df_original):,}")
print(f"Percentage: {(negative_depth_original/len(df_original)*100):.2f}%")

print("\n" + "="*60 + "\n")

# Check cleaned file
print("Checking final_earthquake_data_2002_2025.csv...")
df_clean = pd.read_csv('final_earthquake_data_2002_2025.csv')
negative_depth_clean = (df_clean['Depth'] < 0).sum()
print(f"Rows with Depth < 0: {negative_depth_clean:,}")
print(f"Total rows: {len(df_clean):,}")
print(f"Percentage: {(negative_depth_clean/len(df_clean)*100):.2f}%")
