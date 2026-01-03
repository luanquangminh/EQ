"""
USAGE EXAMPLES - Ví dụ sử dụng
Hướng dẫn các cách sử dụng công cụ xử lý dữ liệu động đất
"""

from usgs_earthquake_preprocessing import USGSEarthquakeProcessor

# ============================================================================
# EXAMPLE 1: Tải và xử lý dữ liệu từ USGS API
# Load and process data from USGS API
# ============================================================================

def example_1_usgs_api():
    """
    Ví dụ 1: Tải dữ liệu trực tiếp từ USGS
    """
    print("\n" + "="*80)
    print("VÍ DỤ 1: TẢI DỮ LIỆU TỪ USGS API")
    print("="*80)
    
    processor = USGSEarthquakeProcessor()
    
    # Tải dữ liệu với tham số tùy chỉnh
    processor.load_data_from_usgs(
        start_time='2024-01-01',
        end_time='2024-12-31',
        min_magnitude=5.0  # Chỉ lấy động đất >= 5.0
    )
    
    # Xử lý từng bước
    processor.drop_columns(['dmin', 'magError', 'magNst'])
    processor.impute_missing_values(['nst', 'gap', 'horizontalError'])
    processor.convert_time_format('time')
    processor.feature_engineering()
    processor.remove_duplicates()
    processor.standardize_columns()
    
    # Lưu kết quả
    processor.save_processed_data('output_2024_earthquakes.csv')


# ============================================================================
# EXAMPLE 2: Xử lý dữ liệu từ file CSV có sẵn
# Process data from existing CSV file
# ============================================================================

def example_2_local_file():
    """
    Ví dụ 2: Xử lý file CSV có sẵn
    """
    print("\n" + "="*80)
    print("VÍ DỤ 2: XỬ LÝ FILE CSV CÓ SẴN")
    print("="*80)
    
    processor = USGSEarthquakeProcessor()
    
    # Đọc file CSV
    processor.load_data_from_file('your_earthquake_data.csv')
    
    # Khám phá dữ liệu
    processor.explore_data()
    
    # Xử lý
    processor.drop_columns(['dmin', 'magError', 'magNst'])
    processor.impute_missing_values(['nst', 'gap', 'horizontalError'])
    processor.convert_time_format('time')
    processor.feature_engineering()
    
    # Lưu
    processor.save_processed_data('processed_output.csv')


# ============================================================================
# EXAMPLE 3: Sử dụng pipeline hoàn chỉnh (đơn giản nhất)
# Use complete pipeline (easiest way)
# ============================================================================

def example_3_complete_pipeline():
    """
    Ví dụ 3: Chạy toàn bộ pipeline tự động
    """
    print("\n" + "="*80)
    print("VÍ DỤ 3: PIPELINE HOÀN CHỈNH (TỰ ĐỘNG)")
    print("="*80)
    
    processor = USGSEarthquakeProcessor()
    
    # Chỉ cần 1 dòng lệnh!
    processor.run_complete_pipeline(
        data_source=None,  # None = tải từ USGS
        output_path='auto_processed_data.csv'
    )


# ============================================================================
# EXAMPLE 4: Xử lý dữ liệu cho khu vực cụ thể
# Process data for specific region
# ============================================================================

def example_4_specific_region():
    """
    Ví dụ 4: Lọc dữ liệu theo khu vực địa lý
    """
    print("\n" + "="*80)
    print("VÍ DỤ 4: LỌC DỮ LIỆU THEO KHU VỰC")
    print("="*80)
    
    processor = USGSEarthquakeProcessor()
    
    # Tải dữ liệu
    processor.load_data_from_usgs(
        start_time='2023-01-01',
        end_time='2024-12-31',
        min_magnitude=4.0
    )
    
    # Lọc theo khu vực (ví dụ: Nhật Bản)
    if processor.raw_data is not None:
        japan_data = processor.raw_data[
            (processor.raw_data['latitude'] >= 24) &
            (processor.raw_data['latitude'] <= 46) &
            (processor.raw_data['longitude'] >= 122) &
            (processor.raw_data['longitude'] <= 146)
        ]
        
        print(f"\n📍 Tìm thấy {len(japan_data)} động đất ở khu vực Nhật Bản")
        
        # Gán lại và xử lý
        processor.raw_data = japan_data
        processor.drop_columns(['dmin', 'magError', 'magNst'])
        processor.impute_missing_values(['nst', 'gap', 'horizontalError'])
        processor.convert_time_format('time')
        processor.save_processed_data('japan_earthquakes.csv')


# ============================================================================
# EXAMPLE 5: Xử lý nhiều file cùng lúc
# Process multiple files at once
# ============================================================================

def example_5_batch_processing():
    """
    Ví dụ 5: Xử lý nhiều file CSV
    """
    print("\n" + "="*80)
    print("VÍ DỤ 5: XỬ LÝ HÀNG LOẠT")
    print("="*80)
    
    import os
    
    # Danh sách file cần xử lý
    input_files = [
        'data1.csv',
        'data2.csv',
        'data3.csv'
    ]
    
    for i, file in enumerate(input_files, 1):
        if os.path.exists(file):
            print(f"\n📂 Đang xử lý file {i}/{len(input_files)}: {file}")
            
            processor = USGSEarthquakeProcessor()
            processor.load_data_from_file(file)
            processor.drop_columns(['dmin', 'magError', 'magNst'])
            processor.impute_missing_values(['nst', 'gap', 'horizontalError'])
            processor.convert_time_format('time')
            
            output_file = f'processed_{file}'
            processor.save_processed_data(output_file)
            
            print(f"✅ Hoàn thành: {output_file}")
        else:
            print(f"⚠️ File không tồn tại: {file}")


# ============================================================================
# EXAMPLE 6: Chỉ khám phá dữ liệu, không xử lý
# Only explore data without processing
# ============================================================================

def example_6_explore_only():
    """
    Ví dụ 6: Chỉ xem thông tin dữ liệu
    """
    print("\n" + "="*80)
    print("VÍ DỤ 6: KHÁM PHÁ DỮ LIỆU")
    print("="*80)
    
    processor = USGSEarthquakeProcessor()
    
    # Tải dữ liệu
    processor.load_data_from_usgs(
        start_time='2024-11-01',
        end_time='2024-11-30',
        min_magnitude=4.5
    )
    
    # Chỉ khám phá, không xử lý
    processor.explore_data()
    processor.get_data_summary()


# ============================================================================
# RUN EXAMPLES / CHẠY VÍ DỤ
# ============================================================================

if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║              USAGE EXAMPLES - VÍ DỤ SỬ DỤNG                      ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)
    
    print("\n📚 Có 6 ví dụ sử dụng:")
    print("1. example_1_usgs_api()        - Tải từ USGS API")
    print("2. example_2_local_file()      - Xử lý file CSV có sẵn")
    print("3. example_3_complete_pipeline() - Pipeline tự động (KHUYẾN NGHỊ)")
    print("4. example_4_specific_region() - Lọc theo khu vực")
    print("5. example_5_batch_processing() - Xử lý nhiều file")
    print("6. example_6_explore_only()    - Chỉ khám phá dữ liệu")
    
    print("\n" + "="*80)
    print("🚀 CHẠY VÍ DỤ 3 - PIPELINE HOÀN CHỈNH (ĐƠN GIẢN NHẤT)")
    print("="*80)
    
    # Chạy ví dụ 3 - Khuyến nghị cho người dùng mới
    try:
        example_3_complete_pipeline()
    except Exception as e:
        print(f"\n⚠️ Lỗi: {str(e)}")
        print("💡 Có thể do không có kết nối internet hoặc USGS API không khả dụng")
        print("💡 Thử sử dụng example_2_local_file() nếu bạn có file CSV")
    
    print("\n" + "="*80)
    print("✅ Để chạy các ví dụ khác, import và gọi hàm tương ứng:")
    print("   from usage_examples import example_1_usgs_api")
    print("   example_1_usgs_api()")
    print("="*80)
