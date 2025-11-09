import streamlit as st
import numpy as np
from train_model import train_model

# Tiêu đề ứng dụng
st.title("Huấn Luyện Mô Hình Nhận Diện Gian Lận")
st.write("Chọn thuật toán để huấn luyện mô hình trên 100,000 mẫu từ creditcard.csv.")

# Đường dẫn đến file dataset
DATASET_PATH = "creditcard.csv"  # Đảm bảo file này nằm trong cùng thư mục với code

# Chọn thuật toán
algorithm = st.selectbox("Chọn thuật toán để huấn luyện:", ["XGBoost", "Random Forest"])
algorithm_key = 'xgboost' if algorithm == "XGBoost" else 'rf'

# Nút để bắt đầu huấn luyện
if st.button("Huấn luyện mô hình"):
    model, scaler, metrics, y_pred = train_model(DATASET_PATH, algorithm=algorithm_key)
    if model is None or scaler is None:
        st.error("Không thể huấn luyện mô hình. Vui lòng kiểm tra file creditcard.csv hoặc đảm bảo dataset có ít nhất 100,000 dòng!")
    else:
        st.success(f"Mô hình {algorithm} đã được huấn luyện và lưu thành công!")
        
        # Hiển thị các chỉ số đánh giá
        st.subheader(f"Chỉ số đánh giá mô hình {algorithm} (trên tập test)")
        st.write(f"- **Accuracy**: {metrics['accuracy']:.4f}")
        st.write(f"- **Precision**: {metrics['precision']:.4f}")
        st.write(f"- **Recall**: {metrics['recall']:.4f}")
        st.write(f"- **F1-score**: {metrics['f1_score']:.4f}")
        st.write(f"- **ROC-AUC**: {metrics['roc_auc']:.4f}")
        
        # Hiển thị số giao dịch gian lận dự đoán
        total = len(y_pred)
        fraud_count_pred = np.sum(y_pred == 1)
        st.metric("Số giao dịch gian lận dự đoán (trên tập test)", 
                  f"{fraud_count_pred}/{total} ({fraud_count_pred/total*100:.2f}%)")