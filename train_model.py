import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
from preprocess import preprocess_data

def train_model(dataset_path, algorithm='xgboost'):
    """
    Huấn luyện mô hình từ mẫu 100,000 dòng. SMOTE (1:50) chỉ áp dụng trên tập train.
    Args:
        dataset_path (str): Đường dẫn đến file CSV.
        algorithm (str): 'rf' cho Random Forest, 'xgboost' cho XGBoost.
    Returns:
        model: Mô hình đã train.
        scaler: Scaler đã fit.
        metrics: Dictionary chứa các chỉ số đánh giá.
        y_pred: Dự đoán trên tập test.
    """
    # Load dữ liệu từ file CSV
    try:
        data = pd.read_csv(dataset_path)
    except FileNotFoundError:
        return None, None, None, None
    
    # Kiểm tra dữ liệu rỗng
    if data.empty:
        return None, None, None, None
    
    # Kiểm tra số dòng của dataset
    if len(data) < 100000:
        return None, None, None, None
    
    # Lấy mẫu 100,000 dòng
    data = data.sample(n=100000, random_state=42)
    
    # Chia train/test
    train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)
    
    # Tiền xử lý tập train (áp dụng SMOTE)
    X_train, y_train, scaler = preprocess_data(train_data, is_train=True, sampling_strategy=0.02)
    if X_train is None:
        return None, None, None, None
    
    # Tiền xử lý tập test (không áp dụng SMOTE)
    X_test, _, _ = preprocess_data(test_data, is_train=False, scaler=scaler)
    if X_test is None:
        return None, None, None, None
    y_test = test_data['Class']
    
    # Chọn mô hình dựa trên thuật toán
    if algorithm == 'rf':
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model_name = "Random Forest"
        model_file = 'rf_model.pkl'
        metrics_file = 'metrics_rf.pkl'
    elif algorithm == 'xgboost':
        model = XGBClassifier(random_state=42, eval_metric='logloss')
        model_name = "XGBoost"
        model_file = 'xgb_model.pkl'
        metrics_file = 'metrics_xgb.pkl'
    else:
        return None, None, None, None
    
    # Train mô hình
    model.fit(X_train, y_train)
    
    # Đánh giá
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]  # Xác suất cho lớp gian lận
    
    # Tính các chỉ số đánh giá
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1_score': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_proba),
        'classification_report': classification_report(y_test, y_pred, output_dict=True)
    }
    
    # Lưu mô hình, scaler và metrics
    joblib.dump(model, model_file)
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(metrics, metrics_file)
    
    return model, scaler, metrics, y_pred