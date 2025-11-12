import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

class model:
    def __init__(self):
        '''
        Khởi tạo pipeline:
        1. TfidfVectorizer: Tương tự như trên.
           - ngram_range=(1, 2) là một lựa chọn tốt. 
           - Bạn có thể thử (1, 3) nhưng có thể chậm hơn.
        2. LogisticRegression:
           - class_weight='balanced': Tự động xử lý mất cân bằng dữ liệu.
           - max_iter=1000: Tăng số vòng lặp để đảm bảo mô hình hội tụ.
           - solver='liblinear': Thường tốt cho dataset nhỏ/trung bình.
        '''
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2))),
            ('clf', LogisticRegression(
                class_weight='balanced', 
                max_iter=1000, 
                solver='liblinear' # Thử solver này
            )),
        ])
    
    def fit(self, XTrain, YTrain):
        self.pipeline.fit(XTrain, YTrain)

    def predict(self, XTest):  
        YTest = self.pipeline.predict(XTest)
        return YTest

    def save(self, model_path='model.pkl'):
        joblib.dump(self.pipeline, model_path)

    def load(self, model_path='model.pkl'):
        self.pipeline = joblib.load(model_path)