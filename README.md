# USGS Earthquake Data Preprocessing Tool
# Công cụ Xử lý Dữ liệu Động Đất USGS

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📖 Giới thiệu / Introduction

**Tiếng Việt:**
Công cụ Python để xử lý dữ liệu động đất từ USGS (United States Geological Survey). Công cụ này tự động hóa các bước tiền xử lý dữ liệu bao gồm: làm sạch dữ liệu, xử lý giá trị thiếu, chuyển đổi thời gian, và tạo các đặc trưng bổ sung.

**English:**
A Python tool for preprocessing earthquake data from USGS (United States Geological Survey). This tool automates preprocessing steps including data cleaning, missing value imputation, time conversion, and feature engineering.

## ✨ Tính năng / Features

### Tiếng Việt:
- ✅ **Tải dữ liệu tự động** từ USGS API
- ✅ **Xử lý dữ liệu thiếu** (Mean Imputation cho nst, gap, horizontalError)
- ✅ **Loại bỏ cột không cần thiết** (dmin, magError, magNst)
- ✅ **Chuyển đổi thời gian** sang datetime với các đặc trưng bổ sung
- ✅ **Feature Engineering** tự động (energy, magnitude_category, depth_category)
- ✅ **Loại bỏ bản ghi trùng lặp**
- ✅ **Chuẩn hóa tên cột** theo format SmartQuake
- ✅ **Báo cáo chi tiết** về quá trình xử lý

### English:
- ✅ **Automatic data loading** from USGS API
- ✅ **Missing value handling** (Mean Imputation for nst, gap, horizontalError)
- ✅ **Drop unnecessary columns** (dmin, magError, magNst)
- ✅ **Time conversion** to datetime with additional features
- ✅ **Automatic Feature Engineering** (energy, magnitude_category, depth_category)
- ✅ **Remove duplicate records**
- ✅ **Column standardization** following SmartQuake format
- ✅ **Detailed processing reports**

## 🚀 Cài đặt / Installation

### Bước 1: Cài đặt Python
Đảm bảo bạn đã cài Python 3.8 trở lên. Kiểm tra bằng lệnh:
```bash
python --version
```

### Bước 2: Cài đặt thư viện
```bash
pip install -r requirements.txt
```

Hoặc cài đặt thủ công:
```bash
pip install pandas numpy requests matplotlib seaborn scikit-learn
```

## 📚 Cách sử dụng / Usage

### Option 1: Sử dụng Pipeline tự động (Khuyến nghị / Recommended)

**Cách đơn giản nhất - Just one command:**

```python
from usgs_earthquake_preprocessing import USGSEarthquakeProcessor

# Tạo processor
processor = USGSEarthquakeProcessor()

# Chạy toàn bộ pipeline tự động
processor.run_complete_pipeline(
    data_source=None,  # None = tải từ USGS API
    output_path='processed_earthquake_data.csv'
)
```

### Option 2: Xử lý file CSV có sẵn

```python
from usgs_earthquake_preprocessing import USGSEarthquakeProcessor

processor = USGSEarthquakeProcessor()

# Chạy pipeline với file CSV
processor.run_complete_pipeline(
    data_source='your_earthquake_data.csv',
    output_path='processed_output.csv'
)
```

### Option 3: Xử lý từng bước (Advanced)

```python
from usgs_earthquake_preprocessing import USGSEarthquakeProcessor

processor = USGSEarthquakeProcessor()

# Bước 1: Tải dữ liệu
processor.load_data_from_usgs(
    start_time='2024-01-01',
    end_time='2024-12-31',
    min_magnitude=5.0
)

# Bước 2: Khám phá dữ liệu
processor.explore_data()

# Bước 3: Loại bỏ cột
processor.drop_columns(['dmin', 'magError', 'magNst'])

# Bước 4: Điền giá trị thiếu
processor.impute_missing_values(['nst', 'gap', 'horizontalError'])

# Bước 5: Chuyển đổi thời gian
processor.convert_time_format('time')

# Bước 6: Feature Engineering
processor.feature_engineering()

# Bước 7: Loại bỏ trùng lặp
processor.remove_duplicates()

# Bước 8: Chuẩn hóa cột
processor.standardize_columns()

# Bước 9: Lưu kết quả
processor.save_processed_data('output.csv')
```

## 📋 Cấu trúc dữ liệu đầu ra / Output Data Structure

Dữ liệu sau khi xử lý sẽ có các cột sau:

| Cột / Column | Mô tả / Description | Kiểu / Type |
|--------------|---------------------|-------------|
| Timestamp | Thời gian động đất (UTC) / Earthquake time (UTC) | datetime64 |
| Magnitude | Độ lớn / Magnitude | float |
| Latitude | Vĩ độ / Latitude (-90 to 90) | float |
| Longitude | Kinh độ / Longitude (-180 to 180) | float |
| Depth | Độ sâu (km) / Depth (km) | float |
| year | Năm / Year | int |
| month | Tháng / Month | int |
| day | Ngày / Day | int |
| hour | Giờ / Hour | int |
| dayofweek | Thứ trong tuần / Day of week (0=Monday) | int |
| dayofyear | Ngày trong năm / Day of year | int |
| energy | Năng lượng (Joules) / Energy (Joules) | float |
| magnitude_category | Phân loại độ lớn / Magnitude category | string |
| depth_category | Phân loại độ sâu / Depth category | string |

### Phân loại / Categories:

**Magnitude Categories:**
- Small: < 5.0
- Moderate: 5.0 - 5.9
- Strong: 6.0 - 6.9
- Major: 7.0 - 7.9
- Great: ≥ 8.0

**Depth Categories:**
- Shallow: < 70 km
- Intermediate: 70 - 300 km
- Deep: > 300 km

## 📁 Cấu trúc thư mục / Project Structure

```
.
├── usgs_earthquake_preprocessing.py  # Main preprocessing tool
├── usage_examples.py                 # Usage examples
├── requirements.txt                  # Dependencies
├── README.md                         # This file
└── processed_earthquake_data.csv     # Output file (after running)
```

## 🔧 Tham số tùy chỉnh / Custom Parameters

### Load Data from USGS API

```python
processor.load_data_from_usgs(
    start_time='2020-01-01',    # Ngày bắt đầu / Start date
    end_time='2024-12-31',      # Ngày kết thúc / End date
    min_magnitude=4.5,          # Độ lớn tối thiểu / Minimum magnitude
    format_type='csv'           # Định dạng / Format
)
```

### Impute Missing Values

```python
processor.impute_missing_values(
    columns_to_impute=['nst', 'gap', 'horizontalError'],
    method='mean'  # Options: 'mean', 'median', 'mode'
)
```

## 📊 Ví dụ kết quả / Example Output

```
📊 TÓM TẮT DỮ LIỆU CUỐI CÙNG / FINAL DATA SUMMARY
================================================================================
🔢 Thông tin chung / General info:
   - Số bản ghi / Records: 15,234
   - Số cột / Columns: 28

📈 Thống kê Magnitude:
   - Min: 4.50
   - Max: 7.80
   - Mean: 5.12
   - Median: 4.90

🌊 Thống kê Depth (km):
   - Min: 0.50
   - Max: 680.00
   - Mean: 45.67
   - Median: 25.30
```

## 🌐 Nguồn dữ liệu / Data Sources

- **USGS Earthquake Catalog**: https://earthquake.usgs.gov/
- **SmartQuake Project**: https://github.com/DreamSoul-AI/SmartQuake

## 📝 Ghi chú quan trọng / Important Notes

### Tiếng Việt:
1. **Kết nối Internet**: Cần kết nối internet để tải dữ liệu từ USGS API
2. **Thời gian xử lý**: Tùy thuộc vào khoảng thời gian và số lượng dữ liệu
3. **Giới hạn API**: USGS API có giới hạn số lượng request, nên chia nhỏ khoảng thời gian nếu cần
4. **Định dạng thời gian**: Tất cả thời gian được chuyển về UTC

### English:
1. **Internet Connection**: Internet connection required to load data from USGS API
2. **Processing Time**: Depends on time range and data volume
3. **API Limits**: USGS API has rate limits, consider splitting time ranges if needed
4. **Time Format**: All times are converted to UTC

## 🐛 Xử lý lỗi / Troubleshooting

### Lỗi: "Failed to retrieve data"
```
Giải pháp:
1. Kiểm tra kết nối internet
2. Giảm khoảng thời gian truy vấn
3. Tăng min_magnitude để giảm số lượng dữ liệu
```

### Lỗi: "Column not found"
```
Giải pháp:
1. Kiểm tra tên cột trong dataset
2. Sử dụng explore_data() để xem các cột có sẵn
```

## 📧 Liên hệ / Contact

Nếu bạn có câu hỏi hoặc gặp vấn đề, vui lòng tạo issue trên GitHub.

If you have questions or issues, please create an issue on GitHub.

## 📄 License

MIT License - Xem file LICENSE để biết thêm chi tiết.

## 🙏 Tài liệu tham khảo / References

1. USGS Earthquake Catalog: https://earthquake.usgs.gov/
2. SmartQuake Project: https://github.com/DreamSoul-AI/SmartQuake
3. Kaggle USGS Analysis: https://www.kaggle.com/code/dkhalidashik/earthquake-prediction-and-analysis-using-usgs-data

---

**Made with ❤️ for Earthquake Data Analysis**

**Được tạo với ❤️ cho Phân tích Dữ liệu Động Đất**
