"""
USGS Earthquake Data Preprocessing Script
Tác giả: Earthquake Data Analysis
Mô tả: Xử lý dữ liệu động đất từ USGS Catalog
"""

import pandas as pd
import numpy as np
import requests
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class USGSEarthquakeProcessor:
    """
    Class xử lý dữ liệu động đất từ USGS
    Preprocessing USGS Earthquake Data
    """
    
    def __init__(self, data_source=None):
        """
        Khởi tạo processor
        
        Parameters:
        -----------
        data_source : str, optional
            Có thể là:
            - URL của USGS API
            - Đường dẫn file CSV local
            - None (sẽ tải dữ liệu mặc định)
        """
        self.data_source = data_source
        self.raw_data = None
        self.processed_data = None
        
    def load_data_from_usgs(self, start_time='2020-01-01', end_time='2024-12-31', 
                           min_magnitude=4.5, format_type='csv'):
        """
        Tải dữ liệu từ USGS API
        Download data from USGS API
        
        Parameters:
        -----------
        start_time : str
            Thời gian bắt đầu (YYYY-MM-DD)
        end_time : str
            Thời gian kết thúc (YYYY-MM-DD)
        min_magnitude : float
            Độ lớn tối thiểu của động đất
        format_type : str
            Định dạng dữ liệu ('csv', 'geojson')
        """
        print("🌍 Đang tải dữ liệu từ USGS Earthquake Catalog...")
        
        base_url = "https://earthquake.usgs.gov/fdsnws/event/1/query"
        
        params = {
            'format': format_type,
            'starttime': start_time,
            'endtime': end_time,
            'minmagnitude': min_magnitude,
            'orderby': 'time'
        }
        
        try:
            response = requests.get(base_url, params=params, timeout=300)
            response.raise_for_status()
            
            if format_type == 'csv':
                from io import StringIO
                self.raw_data = pd.read_csv(StringIO(response.text))
                print(f"✅ Đã tải thành công {len(self.raw_data)} bản ghi động đất")
                print(f"✅ Successfully loaded {len(self.raw_data)} earthquake records")
            else:
                print("⚠️ Chỉ hỗ trợ format CSV trong phiên bản này")
                
        except Exception as e:
            print(f"❌ Lỗi khi tải dữ liệu: {str(e)}")
            print("💡 Tip: Thử giảm khoảng thời gian hoặc tăng min_magnitude")
            
    def load_data_from_file(self, file_path):
        """
        Tải dữ liệu từ file CSV
        Load data from CSV file
        
        Parameters:
        -----------
        file_path : str
            Đường dẫn đến file CSV
        """
        print(f"📂 Đang đọc file: {file_path}")
        
        try:
            self.raw_data = pd.read_csv(file_path)
            print(f"✅ Đã đọc thành công {len(self.raw_data)} bản ghi")
            print(f"✅ Successfully loaded {len(self.raw_data)} records")
        except Exception as e:
            print(f"❌ Lỗi khi đọc file: {str(e)}")
            
    def explore_data(self):
        """
        Khám phá dữ liệu ban đầu
        Explore initial data
        """
        if self.raw_data is None:
            print("⚠️ Chưa có dữ liệu. Vui lòng tải dữ liệu trước.")
            return
        
        print("\n" + "="*80)
        print("📊 THÔNG TIN DỮ LIỆU BAN ĐẦU / INITIAL DATA INFORMATION")
        print("="*80)
        
        print(f"\n🔢 Kích thước dữ liệu / Data shape: {self.raw_data.shape}")
        print(f"   - Số hàng / Rows: {self.raw_data.shape[0]}")
        print(f"   - Số cột / Columns: {self.raw_data.shape[1]}")
        
        print(f"\n📋 Các cột trong dataset / Columns:")
        for i, col in enumerate(self.raw_data.columns, 1):
            print(f"   {i}. {col}")
        
        print(f"\n❓ Giá trị thiếu / Missing values:")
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
            print("   ✅ Không có giá trị thiếu / No missing values")
        
        print(f"\n📈 Thống kê mô tả / Descriptive statistics:")
        print(self.raw_data.describe())
        
        print(f"\n🔍 5 dòng đầu tiên / First 5 rows:")
        print(self.raw_data.head())
        
    def drop_columns(self, columns_to_drop=['dmin', 'magError', 'magNst']):
        """
        Loại bỏ các cột có quá nhiều giá trị thiếu
        Drop columns with too many missing values
        
        Parameters:
        -----------
        columns_to_drop : list
            Danh sách các cột cần loại bỏ
        """
        if self.raw_data is None:
            print("⚠️ Chưa có dữ liệu để xử lý")
            return
        
        print("\n" + "="*80)
        print("🗑️  LOẠI BỎ CÁC CỘT / DROPPING COLUMNS")
        print("="*80)
        
        existing_cols = [col for col in columns_to_drop if col in self.raw_data.columns]
        missing_cols = [col for col in columns_to_drop if col not in self.raw_data.columns]
        
        if existing_cols:
            print(f"\n✅ Đang loại bỏ các cột / Dropping columns: {existing_cols}")
            
            # Hiển thị % missing trước khi drop
            for col in existing_cols:
                missing_pct = (self.raw_data[col].isnull().sum() / len(self.raw_data) * 100).round(2)
                print(f"   - {col}: {missing_pct}% thiếu dữ liệu / missing")
            
            self.raw_data = self.raw_data.drop(columns=existing_cols)
            print(f"\n✅ Đã loại bỏ {len(existing_cols)} cột")
        
        if missing_cols:
            print(f"\n⚠️  Các cột không tồn tại / Columns not found: {missing_cols}")
    
    def impute_missing_values(self, columns_to_impute=['nst', 'gap', 'horizontalError'], 
                             method='mean'):
        """
        Điền giá trị thiếu bằng giá trị trung bình
        Impute missing values with mean
        
        Parameters:
        -----------
        columns_to_impute : list
            Danh sách các cột cần điền giá trị thiếu
        method : str
            Phương pháp điền ('mean', 'median', 'mode')
        """
        if self.raw_data is None:
            print("⚠️ Chưa có dữ liệu để xử lý")
            return
        
        print("\n" + "="*80)
        print("🔧 ĐIỀN GIÁ TRỊ THIẾU / IMPUTING MISSING VALUES")
        print("="*80)
        
        for col in columns_to_impute:
            if col in self.raw_data.columns:
                missing_before = self.raw_data[col].isnull().sum()
                missing_pct = (missing_before / len(self.raw_data) * 100).round(2)
                
                if missing_before > 0:
                    if method == 'mean':
                        fill_value = self.raw_data[col].mean()
                        method_vn = "trung bình"
                    elif method == 'median':
                        fill_value = self.raw_data[col].median()
                        method_vn = "trung vị"
                    else:
                        fill_value = self.raw_data[col].mode()[0]
                        method_vn = "mode"
                    
                    self.raw_data[col].fillna(fill_value, inplace=True)
                    
                    print(f"\n✅ {col}:")
                    print(f"   - Giá trị thiếu / Missing: {missing_before} ({missing_pct}%)")
                    print(f"   - Điền bằng {method_vn} / Filled with {method}: {fill_value:.4f}")
                else:
                    print(f"\n✅ {col}: Không có giá trị thiếu / No missing values")
            else:
                print(f"\n⚠️  {col}: Không tồn tại trong dataset / Not found in dataset")
    
    def convert_time_format(self, time_column='time'):
        """
        Chuyển đổi định dạng thời gian sang datetime
        Convert time format to datetime
        
        Parameters:
        -----------
        time_column : str
            Tên cột thời gian cần chuyển đổi
        """
        if self.raw_data is None:
            print("⚠️ Chưa có dữ liệu để xử lý")
            return
        
        print("\n" + "="*80)
        print("🕐 CHUYỂN ĐỔI ĐỊNH DẠNG THỜI GIAN / CONVERTING TIME FORMAT")
        print("="*80)
        
        if time_column not in self.raw_data.columns:
            print(f"⚠️ Cột '{time_column}' không tồn tại")
            return
        
        try:
            print(f"\n📅 Đang chuyển đổi cột '{time_column}' sang datetime...")
            
            # Chuyển đổi sang datetime
            self.raw_data[time_column] = pd.to_datetime(self.raw_data[time_column], utc=True)
            
            # Tạo các cột bổ sung
            self.raw_data['year'] = self.raw_data[time_column].dt.year
            self.raw_data['month'] = self.raw_data[time_column].dt.month
            self.raw_data['day'] = self.raw_data[time_column].dt.day
            self.raw_data['hour'] = self.raw_data[time_column].dt.hour
            self.raw_data['dayofweek'] = self.raw_data[time_column].dt.dayofweek
            self.raw_data['dayofyear'] = self.raw_data[time_column].dt.dayofyear
            
            print(f"✅ Đã chuyển đổi thành công!")
            print(f"✅ Successfully converted!")
            print(f"\n📊 Các cột thời gian đã tạo / Time columns created:")
            print(f"   - year (năm)")
            print(f"   - month (tháng)")
            print(f"   - day (ngày)")
            print(f"   - hour (giờ)")
            print(f"   - dayofweek (thứ trong tuần, 0=Monday)")
            print(f"   - dayofyear (ngày trong năm)")
            
            print(f"\n🔍 Phạm vi thời gian / Time range:")
            print(f"   - Từ / From: {self.raw_data[time_column].min()}")
            print(f"   - Đến / To: {self.raw_data[time_column].max()}")
            
        except Exception as e:
            print(f"❌ Lỗi khi chuyển đổi thời gian: {str(e)}")
    
    def feature_engineering(self):
        """
        Tạo các đặc trưng bổ sung
        Create additional features
        """
        if self.raw_data is None:
            print("⚠️ Chưa có dữ liệu để xử lý")
            return
        
        print("\n" + "="*80)
        print("⚙️  FEATURE ENGINEERING")
        print("="*80)
        
        # Chuyển đổi magnitude sang năng lượng (energy)
        if 'mag' in self.raw_data.columns:
            print("\n🔬 Tạo cột năng lượng từ magnitude...")
            # E = 10^(1.5*M + 4.8) (công thức Gutenberg-Richter)
            self.raw_data['energy'] = 10 ** (1.5 * self.raw_data['mag'] + 4.8)
            print("✅ Đã tạo cột 'energy'")
        
        # Phân loại magnitude
        if 'mag' in self.raw_data.columns:
            print("\n📊 Phân loại động đất theo magnitude...")
            
            def categorize_magnitude(mag):
                if mag < 5.0:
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
            print("✅ Đã tạo cột 'magnitude_category'")
            print(f"\n📈 Phân bố magnitude:")
            print(self.raw_data['magnitude_category'].value_counts().sort_index())
        
        # Phân loại depth
        if 'depth' in self.raw_data.columns:
            print("\n🌊 Phân loại độ sâu động đất...")
            
            def categorize_depth(depth):
                if depth < 70:
                    return 'Shallow'
                elif 70 <= depth < 300:
                    return 'Intermediate'
                else:
                    return 'Deep'
            
            self.raw_data['depth_category'] = self.raw_data['depth'].apply(categorize_depth)
            print("✅ Đã tạo cột 'depth_category'")
            print(f"\n📊 Phân bố depth:")
            print(self.raw_data['depth_category'].value_counts().sort_index())
    
    def remove_duplicates(self):
        """
        Loại bỏ các bản ghi trùng lặp
        Remove duplicate records
        """
        if self.raw_data is None:
            print("⚠️ Chưa có dữ liệu để xử lý")
            return
        
        print("\n" + "="*80)
        print("🔄 LOẠI BỎ BẢN GHI TRÙNG LẶP / REMOVING DUPLICATES")
        print("="*80)
        
        initial_count = len(self.raw_data)
        self.raw_data = self.raw_data.drop_duplicates()
        final_count = len(self.raw_data)
        duplicates_removed = initial_count - final_count
        
        print(f"\n📊 Kết quả / Results:")
        print(f"   - Số bản ghi ban đầu / Initial: {initial_count}")
        print(f"   - Số bản ghi sau khi loại bỏ / After removal: {final_count}")
        print(f"   - Số bản ghi trùng lặp đã loại / Duplicates removed: {duplicates_removed}")
        
        if duplicates_removed > 0:
            print(f"✅ Đã loại bỏ {duplicates_removed} bản ghi trùng lặp")
        else:
            print("✅ Không có bản ghi trùng lặp")
    
    def standardize_columns(self):
        """
        Chuẩn hóa tên cột theo format SmartQuake
        Standardize column names according to SmartQuake format
        """
        if self.raw_data is None:
            print("⚠️ Chưa có dữ liệu để xử lý")
            return
        
        print("\n" + "="*80)
        print("📝 CHUẨN HÓA TÊN CỘT / STANDARDIZING COLUMN NAMES")
        print("="*80)
        
        # Mapping theo format SmartQuake
        column_mapping = {
            'time': 'Timestamp',
            'mag': 'Magnitude',
            'latitude': 'Latitude',
            'longitude': 'Longitude',
            'depth': 'Depth'
        }
        
        # Chỉ rename các cột tồn tại
        existing_mapping = {k: v for k, v in column_mapping.items() if k in self.raw_data.columns}
        
        if existing_mapping:
            self.raw_data = self.raw_data.rename(columns=existing_mapping)
            print("✅ Đã chuẩn hóa tên cột theo SmartQuake format:")
            for old, new in existing_mapping.items():
                print(f"   - {old} → {new}")
    
    def save_processed_data(self, output_path='processed_earthquake_data.csv'):
        """
        Lưu dữ liệu đã xử lý
        Save processed data
        
        Parameters:
        -----------
        output_path : str
            Đường dẫn file đầu ra
        """
        if self.raw_data is None:
            print("⚠️ Chưa có dữ liệu để lưu")
            return
        
        print("\n" + "="*80)
        print("💾 LƯU DỮ LIỆU / SAVING DATA")
        print("="*80)
        
        try:
            self.processed_data = self.raw_data.copy()
            self.processed_data.to_csv(output_path, index=False)
            
            print(f"\n✅ Đã lưu dữ liệu thành công!")
            print(f"✅ Data saved successfully!")
            print(f"📁 File: {output_path}")
            print(f"📊 Số bản ghi / Records: {len(self.processed_data)}")
            print(f"📋 Số cột / Columns: {len(self.processed_data.columns)}")
            
        except Exception as e:
            print(f"❌ Lỗi khi lưu file: {str(e)}")
    
    def get_data_summary(self):
        """
        Hiển thị tóm tắt dữ liệu cuối cùng
        Display final data summary
        """
        if self.raw_data is None:
            print("⚠️ Chưa có dữ liệu")
            return
        
        print("\n" + "="*80)
        print("📊 TÓM TẮT DỮ LIỆU CUỐI CÙNG / FINAL DATA SUMMARY")
        print("="*80)
        
        print(f"\n🔢 Thông tin chung / General info:")
        print(f"   - Số bản ghi / Records: {len(self.raw_data)}")
        print(f"   - Số cột / Columns: {len(self.raw_data.columns)}")
        
        print(f"\n📋 Danh sách cột / Column list:")
        for i, col in enumerate(self.raw_data.columns, 1):
            dtype = str(self.raw_data[col].dtype)
            missing = self.raw_data[col].isnull().sum()
            print(f"   {i:2d}. {col:30s} - Type: {dtype:15s} - Missing: {missing}")
        
        if 'Magnitude' in self.raw_data.columns:
            print(f"\n📈 Thống kê Magnitude:")
            print(f"   - Min: {self.raw_data['Magnitude'].min():.2f}")
            print(f"   - Max: {self.raw_data['Magnitude'].max():.2f}")
            print(f"   - Mean: {self.raw_data['Magnitude'].mean():.2f}")
            print(f"   - Median: {self.raw_data['Magnitude'].median():.2f}")
        
        if 'Depth' in self.raw_data.columns:
            print(f"\n🌊 Thống kê Depth (km):")
            print(f"   - Min: {self.raw_data['Depth'].min():.2f}")
            print(f"   - Max: {self.raw_data['Depth'].max():.2f}")
            print(f"   - Mean: {self.raw_data['Depth'].mean():.2f}")
            print(f"   - Median: {self.raw_data['Depth'].median():.2f}")
        
        print("\n" + "="*80)
    
    def run_complete_pipeline(self, data_source=None, output_path='processed_earthquake_data.csv'):
        """
        Chạy toàn bộ quy trình xử lý dữ liệu
        Run complete preprocessing pipeline
        
        Parameters:
        -----------
        data_source : str, optional
            Nguồn dữ liệu (file path hoặc None để tải từ USGS)
        output_path : str
            Đường dẫn file đầu ra
        """
        print("\n" + "="*80)
        print("🚀 BẮT ĐẦU QUY TRÌNH XỬ LÝ DỮ LIỆU ĐỘNG ĐẤT")
        print("🚀 STARTING EARTHQUAKE DATA PREPROCESSING PIPELINE")
        print("="*80)
        
        # Bước 1: Load data
        if data_source:
            self.load_data_from_file(data_source)
        else:
            self.load_data_from_usgs(
                start_time='2023-01-01',
                end_time='2024-12-31',
                min_magnitude=4.5
            )
        
        if self.raw_data is None:
            print("❌ Không thể tải dữ liệu. Kết thúc quy trình.")
            return
        
        # Bước 2: Explore data
        self.explore_data()
        
        # Bước 3: Drop columns
        self.drop_columns(['dmin', 'magError', 'magNst'])
        
        # Bước 4: Impute missing values
        self.impute_missing_values(['nst', 'gap', 'horizontalError'], method='mean')
        
        # Bước 5: Convert time
        self.convert_time_format('time')
        
        # Bước 6: Feature engineering
        self.feature_engineering()
        
        # Bước 7: Remove duplicates
        self.remove_duplicates()
        
        # Bước 8: Standardize columns
        self.standardize_columns()
        
        # Bước 9: Get summary
        self.get_data_summary()
        
        # Bước 10: Save data
        self.save_processed_data(output_path)
        
        print("\n" + "="*80)
        print("🎉 HOÀN THÀNH QUY TRÌNH XỬ LÝ!")
        print("🎉 PREPROCESSING PIPELINE COMPLETED!")
        print("="*80 + "\n")


# ============================================================================
# MAIN EXECUTION / THỰC THI CHÍNH
# ============================================================================

if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║        USGS EARTHQUAKE DATA PREPROCESSING TOOL                   ║
    ║        CÔNG CỤ XỬ LÝ DỮ LIỆU ĐỘNG ĐẤT USGS                      ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)
    
    # Tạo processor instance
    processor = USGSEarthquakeProcessor()
    
    # OPTION 1: Tải dữ liệu từ USGS API (tự động)
    # Load data from USGS API (automatic)
    print("\n📌 OPTION 1: Tải dữ liệu từ USGS API")
    print("="*80)
    processor.run_complete_pipeline(
        data_source=None,  # None = tải từ USGS API
        output_path='processed_usgs_earthquake_data.csv'
    )
    
    # OPTION 2: Tải dữ liệu từ file CSV local
    # Load data from local CSV file
    # Bỏ comment các dòng dưới đây nếu bạn có file CSV
    # Uncomment the lines below if you have a CSV file
    """
    print("\n📌 OPTION 2: Tải dữ liệu từ file CSV")
    print("="*80)
    processor_file = USGSEarthquakeProcessor()
    processor_file.run_complete_pipeline(
        data_source='your_earthquake_data.csv',
        output_path='processed_earthquake_output.csv'
    )
    """
    
    print("\n✨ Script hoàn tất! / Script completed!")
    print("📖 Hướng dẫn sử dụng / Usage instructions:")
    print("   1. Chạy script này để xử lý dữ liệu USGS")
    print("   2. Dữ liệu đã xử lý sẽ được lưu vào file CSV")
    print("   3. Có thể dùng cho Machine Learning hoặc phân tích tiếp")
    print("\n" + "="*80)
