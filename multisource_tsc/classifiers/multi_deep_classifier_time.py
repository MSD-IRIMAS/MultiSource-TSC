import numpy as np
import pandas as pd
import tensorflow as tf
import os

from sklearn.utils import check_random_state
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from src.classifiers.multi_deep_classifier import MultiClassifier
from src.utils._utils import create_directory

class MultiClassifierTime:
    def __init__(
        self,
        output_directory,
        n_classes,
        best_file_name,
        model_name,
        init_file_name=None,
        n_classifiers=5,
        batch_size=64,
        n_filters=32,
        n_epochs=1500,
        random_state=1,
    ):
        self.output_directory = output_directory
        self.n_classes = n_classes
        self.model_name = model_name
        self.best_file_name = best_file_name
        self.init_file_name = init_file_name
        self.n_classifiers = n_classifiers
        self.batch_size = batch_size
        self.n_filters = n_filters
        self.n_epochs = n_epochs
        self.random_state = random_state

        self.classifiers = []
        self.classes_ = None  
        self.modalities_config = None  

    def fit(
        self, 
        X_train_dict: dict, 
        y: np.ndarray, 
        X_val_dict: dict = None, 
        y_val: np.ndarray = None
    ):     
        self.classes_ = np.unique(y)
        self.classifiers = []

        self.modalities_config = {}
        for mod_name, mod_data in X_train_dict.items():
            if mod_data.size > 0:
                # Shape structure is typically (samples, length_TS, nb_channels)
                input_shape = mod_data.shape[1:]
                nb_channels = input_shape[-1]
                
                # Check directly if channels equals 1 to set multivariate flag
                is_multivariate = False if nb_channels == 1 else True
                
                # Setup dynamic configurations for this specific modality
                mod_config = {
                    'input_shape': input_shape,
                    'multivariate': is_multivariate
                }
                    
                self.modalities_config[mod_name] = mod_config

        # 2. Train the ensemble
        for n in range(self.n_classifiers):
            current_output_dir = os.path.join(self.output_directory, f"iter_{n}")
            create_directory(current_output_dir)

            cls = MultiClassifier(
                output_directory=current_output_dir,
                modalities_config=self.modalities_config,
                n_classes=self.n_classes,
                model_name=self.model_name,
                best_file_name="best_model_" + str(n) + ".keras",
                init_file_name=self.init_file_name,
                n_classifiers=self.n_classifiers, 
                batch_size=self.batch_size,
                n_filters=self.n_filters,
                n_epochs=self.n_epochs,
                random_state=self.random_state + n  
            )
            
            cls.fit(
                X_train_dict=X_train_dict, 
                ytrain=y,
                X_val_dict=X_val_dict,
                yval=y_val
            ) 
            
            self.classifiers.append(cls)
            
        return self

    def predict(self, X_dict: dict) -> np.ndarray:
        rng = check_random_state(self.random_state)
        proba = self.predict_proba(X_dict)
        
        return np.array(
            [
                self.classes_[int(rng.choice(np.flatnonzero(p == p.max())))]
                for p in proba
            ]
        )

    def predict_proba(self, X_dict: dict) -> np.ndarray:
        first_modality = list(X_dict.keys())[0]
        n_samples = X_dict[first_modality].shape[0]
        
        probs = np.zeros((n_samples, self.n_classes))

        for cls in self.classifiers:
            probs += cls.predict_proba(X_dict)

        probs = probs / self.n_classifiers

        return probs

    def score(self, X_dict: dict, y: np.ndarray) -> dict:
        y_pred = self.predict(X_dict)
        
        acc = accuracy_score(y, y_pred)
        b_acc = balanced_accuracy_score(y, y_pred)
        
        return {
            "accuracy": acc,
            "balanced_accuracy": b_acc
        }