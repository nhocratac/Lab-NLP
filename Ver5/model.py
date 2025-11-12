import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV # <-- Import công cụ mới
from scipy.stats import uniform # Dùng để định nghĩa khoảng cho C

class model:
    def __init__(self):
        # 1. Định nghĩa Pipeline cơ sở
        # Ta sẽ KHÔNG cài đặt C hay min_df ở đây, 
        # vì chúng sẽ được tìm kiếm
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_df=0.9
                # min_df sẽ được tìm kiếm
                # ngram_range sẽ được tìm kiếm
            )),
            ('clf', LogisticRegression(
                class_weight='balanced', 
                max_iter=2000, 
                solver='liblinear'
                # C sẽ được tìm kiếm
            ))
        ])

        # 2. Định nghĩa không gian tham số để tìm kiếm
        # Đây là các giá trị mà RandomizedSearch sẽ chọn ngẫu nhiên
        self.param_distributions = {
            # Thử 3 giá trị cho min_df
            'tfidf__min_df': [1, 2, 3],
            
            # Thử 3 tùy chọn cho n-gram
            'tfidf__ngram_range': [(1, 1), (1, 2), (1, 3)],
            
            # Thử các giá trị C trong một khoảng
            # (uniform(0.5, 10) nghĩa là các giá trị ngẫu nhiên từ 0.5 đến 10.5)
            'clf__C': uniform(0.5, 10),
        }

        # 3. Khởi tạo công cụ tìm kiếm
        self.search = RandomizedSearchCV(
            estimator=self.pipeline,
            param_distributions=self.param_distributions,
            n_iter=8,           # <-- Thử 8 tổ hợp
            cv=3,               # <-- Dùng 3-fold CV cho nhanh
            scoring='f1_macro', # <-- Tối ưu theo Macro F1
            n_jobs=-1,          # <-- Dùng tất cả CPU
            random_state=42     # Để có thể tái lập kết quả
        )
        
        # Biến này sẽ lưu mô hình tốt nhất sau khi fit
        self.best_model = None

    def fit(self, XTrain, YTrain):
        # Huấn luyện công cụ tìm kiếm
        # Nó sẽ tự động tìm ra các tham số tốt nhất
        self.search.fit(XTrain, YTrain)
        
        # Lưu lại mô hình tốt nhất
        self.best_model = self.search.best_estimator_
        
        # (Tùy chọn) In ra tham số tốt nhất nó tìm được
        # Bạn có thể xem được tham số này trong log (nếu server hỗ trợ)
        print("Đã tìm thấy tham số tốt nhất:")
        print(self.search.best_params_)
        print(f"Với điểm F1-macro (trên tập train): {self.search.best_score_}")

    def predict(self, XTest):
        # Dùng mô hình TỐT NHẤT để dự đoán
        if self.best_model:
            YTest = self.best_model.predict(XTest)
            return YTest
        else:
            raise Exception("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")

    def save(self, model_path='model.pkl'):
        # Lưu mô hình TỐT NHẤT
        if self.best_model:
            joblib.dump(self.best_model, model_path)
        else:
            print("Không có mô hình để lưu.")

    def load(self, model_path='model.pkl'):
        # Tải mô hình tốt nhất
        self.best_model = joblib.load(model_path)