import numpy as np

from aeon.transformations.collection.interval_based import QUANTTransformer
from sklearn.ensemble import ExtraTreesClassifier
from aeon.base._base import _clone_estimator

class Multi_Quant_Split:
    def __init__(
        self, 
        interval_depth=2, 
        quantile_divisor=8, 
        estimator=None,
        random_state=42
    ):
        self.interval_depth = interval_depth
        self.quantile_divisor = quantile_divisor
        self.estimator = estimator
        self.random_state = random_state
        
        self.transformers = [] 
        self._estimators = []
        self.y_train = None
        self.classes_ = None
        self._class_dictionary = {}

    def fit(self, X_trains, y_train):
        self.transformers = []
        self._estimators = [] 
        
        self.y_train = np.array(y_train)  
        self.classes_ = np.unique(self.y_train)
        self._class_dictionary = {c: i for i, c in enumerate(self.classes_)}
        
        for X_train_source in X_trains:
            transform = QUANTTransformer(
                interval_depth=self.interval_depth, 
                quantile_divisor=self.quantile_divisor
            )
            X_transformed = transform.fit_transform(X_train_source, self.y_train)
            
            self.transformers.append(transform)
            
            current_estimator = _clone_estimator(
                (
                    ExtraTreesClassifier(
                        n_estimators=200,
                        max_features=0.1,
                        criterion="entropy",
                        class_weight="balanced_subsample",
                        random_state=self.random_state,
                    )
                    if self.estimator is None
                    else self.estimator
                ),
                self.random_state,
            )
            
            current_estimator.fit(X_transformed, self.y_train)
            self._estimators.append(current_estimator)
        
        return self

    def predict_proba(self, X_tests):
        all_probas = []
        
        for X_test_source, transformer, estimator in zip(X_tests, self.transformers, self._estimators):
            X_transformed = transformer.transform(X_test_source)
            probas = estimator.predict_proba(X_transformed)
            all_probas.append(probas)
            
        return np.mean(all_probas, axis=0)

    def predict(self, X_tests):
        avg_probas = self.predict_proba(X_tests)

        return self.classes_[np.argmax(avg_probas, axis=1)]