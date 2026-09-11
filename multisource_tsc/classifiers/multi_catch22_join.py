import numpy as np
from aeon.transformations.collection.feature_based import Catch22
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone

class MultiCatch22Join(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None, random_state=None):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X_trains, y_train):
        """
        X_list: List of time-series arrays from different sources.
        y: Target labels.
        """
        self.classes_ = np.unique(y_train)
        self.transformers_ = []
        transformed_sources = []
        
        # Fit and transform each data source
        for X_source in X_trains:
            transform = Catch22()
            # Use standard fit_transform instead of internal _transform
            X_transformed = transform.fit_transform(X_source, y_train)
            self.transformers_.append(transform)
            transformed_sources.append(X_transformed)
            
        X_joined = np.concatenate(transformed_sources, axis=1)
        
        # Setup and clone the estimator safely
        base_estimator = (
            RandomForestClassifier(n_estimators=200, random_state=self.random_state) 
            if self.estimator is None else self.estimator
        )
        self.estimator_ = clone(base_estimator)
        
        # Fit the final model
        self.estimator_.fit(X_joined, y_train)
        return self

    def _transform_sources(self, X_trains):
        """Helper method for predict and predict_proba"""
        transformed_sources = []
        for i, X_source in enumerate(X_trains):
            X_transformed = self.transformers_[i].transform(X_source)
            transformed_sources.append(X_transformed)
            
        return np.concatenate(transformed_sources, axis=1)

    def predict(self, X_trains):
        X_joined = self._transform_sources(X_trains)
        return self.estimator_.predict(X_joined)

    def predict_proba(self, X_trains):
        X_joined = self._transform_sources(X_trains)
        return self.estimator_.predict_proba(X_joined)