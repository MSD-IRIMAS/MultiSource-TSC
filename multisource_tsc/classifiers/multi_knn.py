import numpy as np
from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
from scipy.stats import mode
from tqdm import tqdm

class Multi_KNN:
    def __init__(self, n_neighbors=3, n_jobs=-1, distance="msm"):    
        self.n_neighbors = n_neighbors
        self.n_jobs = n_jobs
        self.distance = distance
        self.source_classifiers = [] 

    def fit(self, X_trains, y_train):
        """
        Train a KNN for each given source
        """
        self.source_classifiers = []
        
        source_pbar = tqdm(X_trains, desc="Fitting Sources", unit="source")
        for X_source in source_pbar:
            if self.distance == "dtw":
                clf = KNeighborsTimeSeriesClassifier(
                    distance=self.distance,
                    n_neighbors=self.n_neighbors,
                    n_jobs=self.n_jobs
                )
            elif self.distance == "msm":
                clf = KNeighborsTimeSeriesClassifier(
                    distance=self.distance,
                    distance_params={"c": 0.1},
                    n_neighbors=self.n_neighbors,
                    n_jobs=self.n_jobs
                )
            else:
                raise ValueError(f"Unsupported distance: {self.distance}")
            
            clf.fit(X_source, y_train)
            
            self.source_classifiers.append(clf)
            
        return self

    def predict(self, X_tests, y_train):
        """
        Find the K-nearest neighbor for each source and make a global vote.
        """
        all_neighbor_labels = []
        
        n_cases = X_tests[0].shape[0]
        n_sources = len(self.source_classifiers)
        
        pbar = tqdm(total=n_sources * n_cases, desc="Extracting Neighbors", unit="inst")
        
        for s_idx, clf in enumerate(self.source_classifiers):
            source_neighbor_labels = []
            
            X_test_source = X_tests[s_idx]
            
            for test_idx in range(n_cases):
                x_single = X_test_source[test_idx]
                
                if x_single.ndim == 2:
                    x_single = x_single[np.newaxis, :, :]
                
                distances, closest_idx = clf.kneighbors(x_single)
                
                labels = y_train[closest_idx].flatten()
                source_neighbor_labels.append(labels)
                
                pbar.update(1)
            
            all_neighbor_labels.append(source_neighbor_labels)
            
        pbar.close()
        
        stacked_labels = np.array(all_neighbor_labels)
        
        pool_of_neighbors = np.transpose(stacked_labels, (1, 0, 2)).reshape(n_cases, n_sources * self.n_neighbors)

        final_predictions, _ = mode(pool_of_neighbors, axis=1, keepdims=False)
        
        return final_predictions.flatten()