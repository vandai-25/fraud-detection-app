import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import streamlit as st

def preprocess_data(df, is_train=True, scaler=None, sampling_strategy=0.02):
    """
    Tiền xử lý dữ liệu:
    - Kiểm tra giá trị thiếu
    - Xử lý outliers (cho cột Amount)
    - Chuẩn hóa dữ liệu
    - Cân bằng dữ liệu bằng SMOTE (nếu is_train=True)
    Args:
        df: DataFrame đầu vào
        is_train: True nếu là dữ liệu huấn luyện
        scaler: StandardScaler instance (nếu is_train=False)
        sampling_strategy: Tỷ lệ SMOTE (mặc định 0.02, tức 1:50 gian lận/không gian lận)
    """
    # Kiểm tra dữ liệu thiếu
    if df.isnull().any().any():
        st.warning("Phát hiện dữ liệu thiếu. Điền giá trị thiếu bằng 0.")
        df = df.fillna(0)
    
    # Chọn features
    features = ['Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 
                'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 
                'V19', 'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 
                'V28', 'Amount']
    
    # Kiểm tra cột
    if not all(col in df.columns for col in features):
        st.error(f"File CSV thiếu các cột features: {', '.join(features)}. Vui lòng kiểm tra!")
        return None, None, None
    
    X = df[features]
    
    # Xử lý outliers (giới hạn Amount trong khoảng 0 đến 99th percentile)
    if is_train:
        amount_cap = X['Amount'].quantile(0.99)
        X['Amount'] = np.clip(X['Amount'], 0, amount_cap)
    
    # Scale features
    if is_train:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        if scaler is None:
            st.error("Scaler không được cung cấp cho dữ liệu dự đoán!")
            return None, None, None
        X_scaled = scaler.transform(X)
    
    # Nếu là train, áp dụng SMOTE
    if is_train:
        if 'Class' not in df.columns:
            st.error("File train phải có cột 'Class'!")
            return None, None, None
        y = df['Class']
        smote = SMOTE(sampling_strategy=sampling_strategy, random_state=42)
        try:
            X_scaled, y = smote.fit_resample(X_scaled, y)
        except ValueError as e:
            st.warning(f"Không thể áp dụng SMOTE: {e}. Sử dụng dữ liệu gốc.")
        return X_scaled, y, scaler
    return X_scaled, None, scaler