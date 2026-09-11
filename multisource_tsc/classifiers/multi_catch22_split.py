import numpy as np

from aeon.transformations.collection.feature_based import Catch22
from sklearn.ensemble import RandomForestClassifier
from aeon.base._base import _clone_estimator
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

class MultiCatch22Split(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None, random_state=None):
        self.estimator = estimator
        self.random_state = random_state
        
    def fit(self, X_trains, y_train):
        # Renamed X_trains to X to match sklearn API standard
        self.transformers_ = []
        self.estimators_ = [] 
        
        self.y_train_ = np.array(y_train)  
        self.classes_ = np.unique(self.y_train_)
        self._class_dictionary = {c: i for i, c in enumerate(self.classes_)}
        
        for X_source in X_trains:
            transform = Catch22()
            X_transformed = transform.fit_transform(X_source, self.y_train_)
            
            self.transformers_.append(transform)
            
            current_estimator = _clone_estimator(
                (
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=self.random_state,
                    )
                    if self.estimator is None
                    else self.estimator
                ),
                self.random_state,
            )
            
            current_estimator.fit(X_transformed, self.y_train_)
            self.estimators_.append(current_estimator)
        
        return self
       
    def predict_proba(self, X_trains):
        
        probas = []
        for i, X_source in enumerate(X_trains):
            X_transformed = self.transformers_[i].transform(X_source)
            proba = self.estimators_[i].predict_proba(X_transformed)
            probas.append(proba)
        
        avg_proba = np.mean(probas, axis=0)
        return avg_proba
    
    def predict(self, X_trains):
        avg_proba = self.predict_proba(X_trains)
        return self.classes_[np.argmax(avg_proba, axis=1)]