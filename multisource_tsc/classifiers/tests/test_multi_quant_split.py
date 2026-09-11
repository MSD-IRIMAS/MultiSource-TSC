import pytest
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from src.classifiers.multi_quant_split import Multi_Quant_Split

@pytest.fixture
def dummy_data():
    """
    Fixture generating dummy data for tests.
    Simulates 2 data sources (e.g., 2 different sensors).
    Aeon generally expects 3D data (n_samples, n_channels, n_timepoints).
    """
    n_samples_train = 10
    n_samples_test = 4
    
    # Source 1: 1 channel, series of length 15
    X_train_1 = np.random.rand(n_samples_train, 1, 15)
    X_test_1 = np.random.rand(n_samples_test, 1, 15)
    
    # Source 2: 1 channel, series of length 20 (sources can have different lengths)
    X_train_2 = np.random.rand(n_samples_train, 1, 20)
    X_test_2 = np.random.rand(n_samples_test, 1, 20)
    
    # Balanced binary target
    y_train = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    
    X_trains = [X_train_1, X_train_2]
    X_tests = [X_test_1, X_test_2]
    
    return X_trains, y_train, X_tests

def test_init():
    """Checks that the parameters are properly initialized."""
    model = Multi_Quant_Split(interval_depth=3, quantile_divisor=4)
    
    assert model.interval_depth == 3
    assert model.quantile_divisor == 4
    assert model.transformers == []
    assert model._estimators == []
    assert model.y_train is None

def test_fit(dummy_data):
    """Checks that the fit method correctly populates the lists and dictionaries."""
    X_trains, y_train, _ = dummy_data
    
    # Reduce depth for a quick test
    model = Multi_Quant_Split(interval_depth=2, quantile_divisor=2)
    model.fit(X_trains, y_train)
    
    # Check class attributes
    assert len(model.transformers) == 2, "There must be one transformer per source."
    assert len(model._estimators) == 2, "There must be one estimator per source."
    assert np.array_equal(model.classes_, [0, 1]), "The detected classes must be [0, 1]."
    assert model._class_dictionary == {0: 0, 1: 1}

def test_predict_proba(dummy_data):
    """Checks that predict_proba returns the correct dimensions and that the probabilities sum to 1."""
    X_trains, y_train, X_tests = dummy_data
    
    model = Multi_Quant_Split(interval_depth=2, quantile_divisor=2)
    model.fit(X_trains, y_train)
    
    probas = model.predict_proba(X_tests)
    
    # Expected dimensions: (n_samples_test, n_classes) -> (4, 2)
    assert probas.shape == (4, 2)
    # The sum of probabilities for each observation must be equal to 1
    np.testing.assert_allclose(np.sum(probas, axis=1), 1.0)

def test_predict(dummy_data):
    """Checks that predict returns the correct dimensions and valid classes."""
    X_trains, y_train, X_tests = dummy_data
    
    model = Multi_Quant_Split(interval_depth=2, quantile_divisor=2)
    model.fit(X_trains, y_train)
    
    preds = model.predict(X_tests)
    
    # Expected dimension: (n_samples_test,) -> (4,)
    assert preds.shape == (4,)
    # Predictions must be part of the training classes
    assert set(preds).issubset({0, 1})

def test_mismatch_sources_error(dummy_data):
    """Checks that a ValueError is raised if the test sources do not match the training sources."""
    X_trains, y_train, X_tests = dummy_data
    
    model = Multi_Quant_Split(interval_depth=2, quantile_divisor=2)
    model.fit(X_trains, y_train)
    
    # Intentionally passing a single source instead of two
    with pytest.raises(ValueError, match="Number of sources in X_tests should correspond"):
        model.predict([X_tests[0]])

def test_custom_estimator(dummy_data):
    """Checks that a custom estimator can be injected."""
    X_trains, y_train, X_tests = dummy_data
    
    # Use a simple decision tree instead of ExtraTreesClassifier
    custom_tree = DecisionTreeClassifier(random_state=42)
    model = Multi_Quant_Split(estimator=custom_tree, interval_depth=2, quantile_divisor=2)
    model.fit(X_trains, y_train)
    
    # Check that the correct model was cloned and trained
    assert isinstance(model._estimators[0], DecisionTreeClassifier)
    assert isinstance(model._estimators[1], DecisionTreeClassifier)
    
    # Check that prediction still works
    preds = model.predict(X_tests)
    assert preds.shape == (4,)