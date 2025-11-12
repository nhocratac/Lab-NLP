import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


class model:
    def __init__(self):
        '''
        Khởi tạo pipeline:
        1. TfidfVectorizer: Chuyển text thành vector TF-IDF
           - stop_words='english': Lọc stopword tiếng Anh
           - ngram_range=(1, 2): Sử dụng cả từ đơn (unigram) và cặp từ (bigram)
        2. MultinomialNB: Mô hình Naive Bayes
        '''
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2))),
            ('clf', MultinomialNB()),
        ])
    
    def fit(self, XTrain, YTrain):
        '''
        Huấn luyện mô hình với pipeline. 
        Pipeline sẽ tự động áp dụng TfidfVectorizer rồi fit MultinomialNB.
        '''
        self.pipeline.fit(XTrain, YTrain)

    def predict(self, XTest):  
        '''
        Dự đoán nhãn cho XTest.
        Pipeline sẽ tự động transform XTest bằng TfidfVectorizer đã fit, 
        rồi dự đoán bằng MultinomialNB.
        '''
        YTest = self.pipeline.predict(XTest)
        return YTest

    def save(self, model_path='model.pkl'):
        '''Lưu lại mô hình (toàn bộ pipeline)'''
        joblib.dump(self.pipeline, model_path)

    def load(self, model_path='model.pkl'):
        '''Tải mô hình lên'''
        self.pipeline = joblib.load(model_path)