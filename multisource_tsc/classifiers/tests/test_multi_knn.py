import pytest
import numpy as np
from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier

from src.classifiers.multi_knn import Multi_KNN

@pytest.fixture
def dummy_data():
    """
    Fixture to generate dummy multivariate data compatible with aeon.
    Expected dimensions per source: (n_cases, n_channels, n_timepoints)
    """
    n_sources = 2
    n_cases_train = 5
    n_cases_test = 3
    n_channels = 2
    n_timepoints = 10
    
    # X_trains: List of 2 arrays (sources), of dimension (5, 2, 10)
    X_trains = [np.random.rand(n_cases_train, n_channels, n_timepoints) for _ in range(n_sources)]
    # y_train: Class labels for the 5 training samples
    y_train = np.array([0, 1, 0, 1, 0])
    
    # X_tests: List of 2 arrays (sources), of dimension (3, 2, 10)
    X_tests = [np.random.rand(n_cases_test, n_channels, n_timepoints) for _ in range(n_sources)]
    
    return X_trains, y_train, X_tests

def test_initialization():
    """Test that the attributes are properly initialized."""
    model = Multi_KNN(n_neighbors=5, n_jobs=2, distance="dtw")
    
    assert model.n_neighbors == 5
    assert model.n_jobs == 2
    assert model.distance == "dtw"
    assert model.source_classifiers == []

def test_fit_unsupported_distance(dummy_data):
    """Test that using an unsupported distance raises a ValueError."""
    X_trains, y_train, _ = dummy_data
    model = Multi_KNN(distance="euclidean") 
    
    with pytest.raises(ValueError, match="Unsupported distance: euclidean"):
        model.fit(X_trains, y_train)

def test_fit_functionality(dummy_data):
    """Test that training properly creates the internal classifiers with the correct distance."""
    X_trains, y_train, _ = dummy_data
    model = Multi_KNN(n_neighbors=3, distance="dtw")
    
    model.fit(X_trains, y_train)
    
    # Check that there is exactly 1 classifier per source
    assert len(model.source_classifiers) == len(X_trains)
    
    # Check that they are properly configured KNeighborsTimeSeriesClassifier
    for clf in model.source_classifiers:
        assert isinstance(clf, KNeighborsTimeSeriesClassifier)
        assert clf.distance == "dtw"
        assert clf.n_neighbors == 3

def test_predict_functionality(dummy_data):
    """Test that prediction works and returns the correct dimensions/types."""
    X_trains, y_train, X_tests = dummy_data
    
    # n_neighbors must be less than or equal to the number of training samples (5)
    model = Multi_KNN(n_neighbors=2, distance="dtw")
    model.fit(X_trains, y_train)
    
    predictions = model.predict(X_tests, y_train)
    
    n_cases_test = X_tests[0].shape[0]
    
    assert isinstance(predictions, np.ndarray), "Predictions must be a numpy array"
    assert predictions.shape == (n_cases_test,), f"Expected dimension is ({n_cases_test},)"
    
    unique_classes = np.unique(y_train)
    for pred in predictions:
        assert pred in unique_classes, f"Prediction {pred} does not exist in y_train"

def test_msm_distance_parameters(dummy_data):
    """Specific test to ensure the MSM distance properly integrates the 'c' parameter."""
    X_trains, y_train, _ = dummy_data
    model = Multi_KNN(n_neighbors=1, distance="msm")
    
    model.fit(X_trains, y_train)
    
    for clf in model.source_classifiers:
        assert clf.distance == "msm"
        assert "c" in clf.distance_params
        assert clf.distance_params["c"] == 0.1