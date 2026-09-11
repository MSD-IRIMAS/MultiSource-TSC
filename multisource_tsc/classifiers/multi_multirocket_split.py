import numpy as np
from aeon.transformations.collection.convolution_based import MultiRocket
from src.utils.logistic_regression import LogisticRegression
from sklearn.pipeline import make_pipeline

class Multi_MultiRocket_Split:
    def __init__(self, n_jobs=-1):
        self.n_jobs = n_jobs
        self.source_pipelines = [] 
        self.y_train = None
        self.classes_ = None
        self.classifier = None

    def fit(self, X_trains, y_train):
        """
        Train a (MultiRocket + Logistic Regression) model for each source 
        """
        self.source_pipelines = []
        self.y_train = np.array(y_train)  
        self.classes_ = np.unique(self.y_train) 
        
        for X_train_source in X_trains:
            transform = MultiRocket(n_jobs=self.n_jobs)
            X_train_transformed = transform.fit_transform(X_train_source)
            
            self.classifier = LogisticRegression(
                num_features=X_train_transformed.shape[-1]
            )
            
            self.classifier.fit(
                x_train=X_train_transformed, 
                y_train=self.y_train
            )  
            
            self.source_pipelines.append((transform, self.classifier))
            
        return self

    def predict_proba(self, X_tests):
        all_source_probas = []
        
        for s_idx, (transform, clf) in enumerate(self.source_pipelines):
            X_test_source = X_tests[s_idx]
            
            X_test_transformed = transform.transform(X_test_source)
            
            probas = clf.predict_proba(X_test_transformed)
            all_source_probas.append(probas)
        
        avg_probas = np.mean(all_source_probas, axis=0)
        return avg_probas
        
    def predict(self, X_tests):
        avg_probas = self.predict_proba(X_tests)
        max_prob_indices = np.argmax(avg_probas, axis=1)
        predicted_labels = self.classes_[max_prob_indices]
        
        return predicted_labels