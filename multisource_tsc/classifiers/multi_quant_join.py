import numpy as np

from aeon.transformations.collection.interval_based import QUANTTransformer
from sklearn.ensemble import ExtraTreesClassifier
from aeon.base._base import _clone_estimator

class Multi_Quant_Join:
    """
    Make a Quant transformation for each source and concatenate embeddings to train
    an ExtraTreesClassifier. 
    """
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
        self._estimator = None
        self.y_train = None
        self.classes_ = None
        self._class_dictionary = {}

    def fit(self, X_trains, y_train):
        self.transformers = []
        self.y_train = np.array(y_train)  
        self.classes_ = np.unique(self.y_train)

        self._class_dictionary = {c: i for i, c in enumerate(self.classes_)}
        
        transformed_sources = []
        
        for X_train_source in X_trains:
            transform = QUANTTransformer(
                interval_depth=self.interval_depth, 
                quantile_divisor=self.quantile_divisor
            )
            X_transformed = transform.fit_transform(X_train_source, self.y_train)
            self.transformers.append(transform)
            transformed_sources.append(X_transformed)
            
        X_train_joined = np.concatenate(transformed_sources, axis=1)
        
        self._estimator = _clone_estimator(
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

        self._estimator.fit(X_train_joined, self.y_train)
        return self

    def _transform_features(self, X_inputs):
        if len(X_inputs) != len(self.transformers):
            raise ValueError(f"Attendu {len(self.transformers)} sources, reçu {len(X_inputs)}.")
            
        transformed_sources = []
        for X_input_source, transformer in zip(X_inputs, self.transformers):
            transformed_sources.append(transformer.transform(X_input_source))
            
        return np.concatenate(transformed_sources, axis=1)

    def predict(self, X_tests):
        X_test_joined = self._transform_features(X_tests)
        return self._estimator.predict(X_test_joined)

    def predict_proba(self, X_tests):
        X_test_joined = self._transform_features(X_tests)
        
        m = getattr(self._estimator, "predict_proba", None)
        if callable(m):
            return self._estimator.predict_proba(X_test_joined)
        else:
            dists = np.zeros((X_test_joined.shape[0], len(self.classes_)))
            preds = self._estimator.predict(X_test_joined)
            for i in range(0, X_test_joined.shape[0]):
                dists[i, self._class_dictionary[preds[i]]] = 1
            return dists