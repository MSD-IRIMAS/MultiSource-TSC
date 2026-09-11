import numpy as np
import os

from src.architecture.litemv import LITEMV
from src.architecture.tempcnn import TempCNN
from src.utils._utils import create_directory
from sklearn.utils import check_random_state

class ClassifierTime():
    def __init__(
        self,
        output_directory,
        n_classes,
        model_name = "lite", # "lite", "tempcnn"
        kernel_size = 40,
        n_classifiers = 5,
        batch_size=64,
        n_filters=32,
        n_epochs=250,
        verbose=True,
        use_custom_filters=True,
        use_dilation=True,
        use_multiplexing=True,
        random_state=1,
    ):

        self.output_directory = output_directory

        self.n_classes = n_classes
        
        self.model_name = model_name

        self.n_classifiers = n_classifiers

        self.verbose = verbose

        self.n_filters = n_filters

        self.use_custom_filters = use_custom_filters
        self.use_dilation = use_dilation
        self.use_multiplexing = use_multiplexing

        self.kernel_size = kernel_size

        self.batch_size = batch_size
        self.n_epochs = n_epochs

        self.random_state = random_state

    def fit(self, x_trains, ytrain, x_vals=None, yval=None):
        self.classes_ = np.unique(ytrain)
        self.classifiers = []
        
        if x_vals is not None and yval is not None:
            x_vals = [None] * len(x_trains)
            
        output_dir_model = os.path.join(self.output_directory, self.model_name)
        create_directory(output_dir_model)

        nb = 0

        for x_train, x_val in zip(x_trains, x_vals):
            
            output_dir_n = os.path.join(output_dir_model, str(nb))
            create_directory(output_dir_n)
            nb += 1
            
            for n in range(self.n_classifiers):
                current_output_dir = os.path.join(output_dir_n, f"iter_{n}")
                create_directory(current_output_dir)
                
                if self.model_name == "lite":
                    cls = LITEMV(
                        output_directory=current_output_dir + "/",
                        length_TS=x_train.shape[1],
                        n_classes=self.n_classes,
                        nb_channels=x_train.shape[2],
                        kernel_size=self.kernel_size,
                        batch_size=self.batch_size,
                        n_filters=self.n_filters,
                        n_epochs=self.n_epochs,
                        verbose=self.verbose,

                    )
                elif self.model_name == "tempcnn":
                    
                    cls = TempCNN(
                        output_directory=current_output_dir + "/",
                        length_TS=x_train.shape[1],
                        n_classes=self.n_classes,
                        nb_channels=x_train.shape[2],   
                    )

                cls._fit(x_train, ytrain, x_val, yval) 

                self.classifiers.append(cls)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        X: np.ndarray de forme (n_samples, n_steps, n_features)
        """
        rng = check_random_state(self.random_state)
        
        proba = self.predict_proba(X)
        
        return np.array(
            [
                self.classes_[int(rng.choice(np.flatnonzero(p == p.max())))]
                for p in proba
            ]
        )

    def predict_proba(self, X_list: list) -> np.ndarray:
        """
        X_list: Liste de np.ndarray, un pour chaque modalité
        """
        probs = np.zeros((X_list[0].shape[0], self.n_classes))
        
        # Track our absolute index in the flat self.classifiers list
        classifier_idx = 0 
        
        for X_modality in X_list:
            X_swapped = np.swapaxes(X_modality, 1, 2)
            
            # Predict only with the models trained on this specific modality
            for _ in range(self.n_classifiers):
                model = self.classifiers[classifier_idx]
                probs += model.predict_proba(X_swapped)
                classifier_idx += 1

        # Average over total number of classifiers
        probs = probs / len(self.classifiers)

        return probs