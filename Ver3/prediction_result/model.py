import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

class model:
    def __init__(self):
        '''
        Khởi tạo pipeline TỐI ƯU HÓA:
        
        1. TfidfVectorizer:
           - BỎ stop_words='english'.
           - max_df=0.9: Lọc các từ xuất hiện ở > 90% tài liệu (stopword theo ngữ cảnh).
           - min_df=3: Lọc các từ nhiễu (xuất hiện < 3 lần).
           - ngram_range=(1, 3): Thử nghiệm với cả trigram (cụm 3 từ),
                                  "not very good" sẽ là một feature.
        
        2. LogisticRegression:
           - class_weight='balanced': VẪN QUAN TRỌNG NHẤT
           - max_iter=2000: Tăng số vòng lặp cho chắc chắn hội tụ.
           - solver='liblinear': Tốt cho dạng bài này.
           - C=1.0: Tham số điều chuẩn (regularization), 1.0 là mặc định tốt.
        '''
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                ngram_range=(1, 3), 
                max_df=0.9, 
                min_df=3
            )),
            ('clf', LogisticRegression(
                class_weight='balanced', 
                max_iter=2000, 
                solver='liblinear',
                C=1.0 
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