import numpy as np
from aeon.transformations.collection.convolution_based import MultiRocket
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

class Multi_MultiRocket_Join:
    def __init__(self, n_jobs=1):
        self.n_jobs = n_jobs
        self.transformers = [] 
        self.classifier = None
        self.y_train = None
        self.classes_ = None

    def fit(self, X_trains, y_train):
        """
        X_trains: A list of time series arrays, e.g., [X_source_1, X_source_2, ...]
        """
        self.transformers = []
        self.y_train = np.array(y_train)  
        self.classes_ = np.unique(self.y_train) 
        
        transformed_sources = []
        
        for X_train_source in X_trains:
            print(f"Transforming source with shape {X_train_source.shape} using MultiRocket...")
            transform = MultiRocket(n_jobs=self.n_jobs, n_kernels=1000)
            X_train_transformed = transform.fit_transform(X_train_source)
            transformed_sources.append(X_train_transformed)
            self.transformers.append(transform)
            
        X_train_joined = np.concatenate(transformed_sources, axis=1)
        
        self.classifier = make_pipeline(
            StandardScaler(),
            RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
        )
        
        self.classifier.fit(X_train_joined, self.y_train)
        return self
    
    def predict(self, X_tests):
        transformed_sources = []
        
        for s_idx, transform in enumerate(self.transformers):
            X_test_source = X_tests[s_idx]
            X_test_transformed = transform.transform(X_test_source)
            transformed_sources.append(X_test_transformed)
        
        X_test_joined = np.concatenate(transformed_sources, axis=1)
        return self.classifier.predict(X_test_joined)
    
    def decision_function(self, X_tests):
        transformed_sources = []
        
        for s_idx, transform in enumerate(self.transformers):
            X_test_source = X_tests[s_idx]
            X_test_transformed = transform.transform(X_test_source)
            transformed_sources.append(X_test_transformed)
        
        X_test_joined = np.concatenate(transformed_sources, axis=1)
        return self.classifier.decision_function(X_test_joined)