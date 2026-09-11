import pytest
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import RidgeClassifier

from src.classifiers.multi_quant_join import Multi_Quant_Join

@pytest.fixture
def dummy_data():
    """
    Fixture generating dummy data for tests.
    Simulates the typical format of the 'aeon' library (n_samples, n_channels, n_timepoints).
    """
    # Source 1: 10 samples, 1 channel, 20 timepoints
    X_train_1 = np.random.rand(10, 1, 20)
    # Source 2: 10 samples, 1 channel, 15 timepoints
    X_train_2 = np.random.rand(10, 1, 15)
    
    X_trains = [X_train_1, X_train_2]
    # Balanced binary labels
    y_train = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    
    # Test data (4 samples)
    X_test_1 = np.random.rand(4, 1, 20)
    X_test_2 = np.random.rand(4, 1, 15)
    X_tests = [X_test_1, X_test_2]
    
    return X_trains, y_train, X_tests


def test_init():
    """Checks the initialization of default and custom attributes."""
    # Test default parameters
    model = Multi_Quant_Join()
    assert model.interval_depth == 2
    assert model.quantile_divisor == 8
    assert model.estimator is None
    assert model.random_state == 42
    assert model.transformers == []

    # Test with custom parameters
    custom_estimator = RandomForestClassifier()
    model_custom = Multi_Quant_Join(
        interval_depth=3, 
        quantile_divisor=4, 
        estimator=custom_estimator,
        random_state=123
    )
    assert model_custom.interval_depth == 3
    assert model_custom.quantile_divisor == 4
    assert model_custom.estimator is custom_estimator
    assert model_custom.random_state == 123


def test_fit(dummy_data):
    """Checks that the fit method correctly populates the transformers and instantiates the estimator."""
    X_trains, y_train, _ = dummy_data
    model = Multi_Quant_Join()
    
    returned_model = model.fit(X_trains, y_train)
    
    # Check that the method returns self
    assert returned_model is model
    
    # We have 2 input sources, so we expect 2 transformers
    assert len(model.transformers) == 2
    
    # Check that the base estimator is properly instantiated (ExtraTreesClassifier by default)
    assert isinstance(model._estimator, ExtraTreesClassifier)
    
    # Check the correct retrieval of classes
    assert np.array_equal(model.classes_, [0, 1])
    assert model._class_dictionary == {0: 0, 1: 1}


def test_predict(dummy_data):
    """Checks that the predict method returns the correct output format."""
    X_trains, y_train, X_tests = dummy_data
    model = Multi_Quant_Join()
    model.fit(X_trains, y_train)
    
    preds = model.predict(X_tests)
    
    assert isinstance(preds, np.ndarray)
    assert preds.shape == (4,)  # We have 4 samples in the test
    assert set(preds).issubset({0, 1})  # Predictions must be valid


def test_predict_proba_with_proba_support(dummy_data):
    """Checks predict_proba with the default estimator that supports this method."""
    X_trains, y_train, X_tests = dummy_data
    model = Multi_Quant_Join()
    model.fit(X_trains, y_train)
    
    probas = model.predict_proba(X_tests)
    
    assert isinstance(probas, np.ndarray)
    assert probas.shape == (4, 2)  # 4 samples, 2 possible classes
    
    # The sum of probabilities for each sample must be approximately 1
    np.testing.assert_allclose(np.sum(probas, axis=1), 1.0)


def test_predict_proba_without_proba_support(dummy_data):
    """
    Checks the operation of the 'if callable(m)' fallback of predict_proba 
    with a model that does not natively implement it (e.g., RidgeClassifier).
    """
    X_trains, y_train, X_tests = dummy_data
    
    # RidgeClassifier does not have a `predict_proba` method
    model = Multi_Quant_Join(estimator=RidgeClassifier())
    model.fit(X_trains, y_train)
    
    probas = model.predict_proba(X_tests)
    
    assert isinstance(probas, np.ndarray)
    assert probas.shape == (4, 2)
    
    # The fallback generates hard '1's for the predicted class and '0's for the others
    assert np.all(np.isin(probas, [0, 1]))
    np.testing.assert_allclose(np.sum(probas, axis=1), 1.0)


def test_transform_features_length_error(dummy_data):
    """Checks that an exception is raised if the number of sources does not match the training."""
    X_trains, y_train, X_tests = dummy_data
    model = Multi_Quant_Join()
    model.fit(X_trains, y_train)
    
    # Simulating an error by adding a third source to the test data
    X_tests_invalid = X_tests + [np.random.rand(4, 1, 10)]
    
    # We expect the ValueError defined in your class to be triggered
    with pytest.raises(ValueError, match="2 sources instead of 3."):
         model.predict(X_tests_invalid)