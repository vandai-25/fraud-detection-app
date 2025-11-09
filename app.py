import streamlit as st
import pandas as pd
import joblib
from preprocess import preprocess_data

# Tiêu đề ứng dụng
st.title("MÔ HÌNH HỌC MÁY PHÁT HIỆN GIAO DỊCH GIAN LẬN TRONG NỀN TẢNG TÀI CHÍNH SỐ ")
st.write("Chọn thuật toán và tải lên file CSV để kiểm tra gian lận.")

# Chọn thuật toán
algorithm = st.selectbox("Chọn thuật toán để dự đoán:", ["XGBoost", "Random Forest"])
algorithm_key = 'xgboost' if algorithm == "XGBoost" else 'rf'

# Load mô hình và scaler
model_file = 'rf_model.pkl' if algorithm_key == 'rf' else 'xgb_model.pkl'

try:
    model = joblib.load(model_file)
    scaler = joblib.load('scaler.pkl')
except FileNotFoundError:
    st.error(f"Không tìm thấy file {model_file} hoặc scaler.pkl. Vui lòng huấn luyện mô hình trước bằng train_app.py!")
    model = None
    scaler = None

# Kiểm tra nếu mô hình và scaler đã được load
if model is not None and scaler is not None:
    st.success(f"Mô hình {algorithm} đã sẵn sàng để dự đoán!")
    
    # Upload file CSV để dự đoán
    uploaded_file = st.file_uploader("Chọn file CSV để phân tích", type="csv")

    if uploaded_file is not None:
        # Đọc file
        df = pd.read_csv(uploaded_file)
        st.write("Dữ liệu đầu vào (5 hàng đầu):")
        st.dataframe(df.head())
        
        # Kiểm tra cột Class
        if 'Class' in df.columns:
            st.warning("Phát hiện cột 'Class' - sẽ được ghi nhận nhưng không dùng để dự đoán.")
        
        # Tiền xử lý dữ liệu upload
        X_scaled, _, _ = preprocess_data(df, is_train=False, scaler=scaler)
        if X_scaled is None:
            st.error("Không thể xử lý file upload. Vui lòng kiểm tra định dạng!")
        else:
            # Dự đoán
            predictions = model.predict(X_scaled)
            probabilities = model.predict_proba(X_scaled)[:, 1]  # Xác suất gian lận
            
            # Thêm kết quả vào DataFrame
            df['Prediction'] = predictions
            df['Fraud_Probability'] = probabilities
            
            # Hiển thị kết quả
            st.write("Kết quả phân tích:")
            features = ['Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 
                        'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 
                        'V19', 'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 
                        'V28', 'Amount']
            # Hiển thị các cột cần thiết
            display_cols = [col for col in features + ['Prediction', 'Fraud_Probability'] if col in df.columns]
            st.dataframe(df[display_cols])
            
            # Thống kê số giao dịch gian lận
            fraud_count = (predictions == 1).sum()
            total = len(predictions)
            st.metric("Số giao dịch gian lận dự đoán", f"{fraud_count}/{total} ({fraud_count/total*100:.2f}%)")
            
            # Biểu đồ phân bố xác suất gian lận
            st.subheader("Biểu đồ phân bố xác suất gian lận")
            chart_data = pd.DataFrame({
                'Dự đoán': ['Không gian lận', 'Gian lận'],
                'Xác suất trung bình': [
                    df[df['Prediction'] == 0]['Fraud_Probability'].mean() if (df['Prediction'] == 0).any() else 0,
                    df[df['Prediction'] == 1]['Fraud_Probability'].mean() if (df['Prediction'] == 1).any() else 0
                ]
            })
            st.bar_chart(chart_data.set_index('Dự đoán')['Xác suất trung bình'])
            
            # Tải xuống kết quả
            csv_result = df.to_csv(index=False).encode('utf-8')
            st.download_button("Tải kết quả CSV", csv_result, "fraud_results.csv", "text/csv")
