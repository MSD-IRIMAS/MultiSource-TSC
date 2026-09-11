import pytest
import numpy as np
from unittest.mock import patch, MagicMock

from src.classifiers.multi_multirocket_split import Multi_MultiRocket_Split

@pytest.fixture
def dummy_data():
    """Generates dummy data for testing."""
    n_samples = 10
    n_features = 50
    
    # 2 modalities/sources
    X_train_s1 = np.random.rand(n_samples, 1, n_features)
    X_train_s2 = np.random.rand(n_samples, 1, n_features)
    X_val_s1 = np.random.rand(5, 1, n_features)
    X_val_s2 = np.random.rand(5, 1, n_features)
    
    y_train = np.array([0, 1, 0, 1, 2, 2, 0, 1, 2, 0])
    y_val = np.array([0, 1, 2, 0, 1])
    
    X_trains_no_val = [(X_train_s1, None), (X_train_s2, None)]
    X_trains_with_val = [(X_train_s1, X_val_s1), (X_train_s2, X_val_s2)]
    
    X_tests = [np.random.rand(5, 1, n_features), np.random.rand(5, 1, n_features)]
    
    return X_trains_no_val, X_trains_with_val, y_train, y_val, X_tests


def test_init():
    """Test initialization parameters."""
    model = Multi_MultiRocket_Split(n_jobs=4)
    assert model.n_jobs == 4
    assert model.source_pipelines == []
    assert model.y_train is None
    assert model.classes_ is None


@patch('src.classifiers.multi_multirocket_split.LogisticRegression')
@patch('src.classifiers.multi_multirocket_split.MultiRocket')
def test_fit_without_validation(MockMultiRocket, MockLogReg, dummy_data):
    """Test the fit method when no validation data is provided."""
    X_trains_no_val, _, y_train, _, _ = dummy_data
    
    # Setup mocks
    mock_mr_instance = MagicMock()
    # Need to return an array so .shape[-1] works in LogisticRegression init
    mock_mr_instance.fit_transform.return_value = np.random.rand(10, 100) 
    MockMultiRocket.return_value = mock_mr_instance
    
    mock_lr_instance = MagicMock()
    MockLogReg.return_value = mock_lr_instance

    model = Multi_MultiRocket_Split(n_jobs=2)
    model.fit(X_trains_no_val, y_train)
    
    # Assertions
    assert np.array_equal(model.classes_, [0, 1, 2])
    assert len(model.source_pipelines) == 2
    
    # Check if MultiRocket was called correctly for both sources
    assert mock_mr_instance.fit_transform.call_count == 2
    mock_mr_instance.transform.assert_not_called()  # Because X_val is None
    
    # Check if LogisticRegression was initialized and fitted correctly
    assert MockLogReg.call_count == 2
    MockLogReg.assert_called_with(num_features=100, n_jobs=2)
    assert mock_lr_instance.fit.call_count == 2


@patch('src.classifiers.multi_multirocket_split.LogisticRegression')
@patch('src.classifiers.multi_multirocket_split.MultiRocket')
def test_fit_with_validation(MockMultiRocket, MockLogReg, dummy_data):
    """Test the fit method when validation data is provided."""
    _, X_trains_with_val, y_train, y_val, _ = dummy_data
    
    mock_mr_instance = MagicMock()
    mock_mr_instance.fit_transform.return_value = np.random.rand(10, 100)
    mock_mr_instance.transform.return_value = np.random.rand(5, 100)
    MockMultiRocket.return_value = mock_mr_instance
    
    mock_lr_instance = MagicMock()
    MockLogReg.return_value = mock_lr_instance

    model = Multi_MultiRocket_Split()
    model.fit(X_trains_with_val, y_train, y_val=y_val)
    
    # MultiRocket should have transformed the validation data this time
    assert mock_mr_instance.transform.call_count == 2
    
    # Inspect the arguments passed to the Logistic Regression fit
    _, kwargs = mock_lr_instance.fit.call_args
    assert 'x_val' in kwargs and kwargs['x_val'] is not None
    assert 'y_val' in kwargs and np.array_equal(kwargs['y_val'], y_val)


def test_predict_proba():
    """Test that predict_proba correctly averages the probabilities across pipelines."""
    model = Multi_MultiRocket_Split()
    
    # Create two dummy pipelines to inject directly into the model
    # Pipeline 1
    mock_trans_1 = MagicMock()
    mock_trans_1.transform.return_value = "transformed_1"
    mock_clf_1 = MagicMock()
    mock_clf_1.predict_proba.return_value = np.array([[0.2, 0.8], [0.4, 0.6]])
    
    # Pipeline 2
    mock_trans_2 = MagicMock()
    mock_trans_2.transform.return_value = "transformed_2"
    mock_clf_2 = MagicMock()
    mock_clf_2.predict_proba.return_value = np.array([[0.6, 0.4], [0.8, 0.2]])
    
    model.source_pipelines = [(mock_trans_1, mock_clf_1), (mock_trans_2, mock_clf_2)]
    
    # Dummy test data (one for each source)
    X_tests = ["data_source_1", "data_source_2"]
    
    avg_probas = model.predict_proba(X_tests)
    
    # Assert data was routed correctly
    mock_trans_1.transform.assert_called_once_with("data_source_1")
    mock_clf_1.predict_proba.assert_called_once_with("transformed_1")
    
    mock_trans_2.transform.assert_called_once_with("data_source_2")
    mock_clf_2.predict_proba.assert_called_once_with("transformed_2")
    
    # Assert the averaging logic is mathematically correct
    expected_avg = np.array([[0.4, 0.6], [0.6, 0.4]])
    np.testing.assert_array_almost_equal(avg_probas, expected_avg)


def test_predict():
    """Test that predict correctly applies argmax and maps to class labels."""
    model = Multi_MultiRocket_Split()
    model.classes_ = np.array(['cat', 'dog', 'bird']) # Using string labels to test mapping
    
    # Mock predict_proba so we only test the logic specific to predict()
    dummy_probas = np.array([
        [0.1, 0.8, 0.1],  # Max at index 1 ('dog')
        [0.6, 0.3, 0.1],  # Max at index 0 ('cat')
        [0.2, 0.3, 0.5]   # Max at index 2 ('bird')
    ])
    model.predict_proba = MagicMock(return_value=dummy_probas)
    
    X_tests = ["dummy_test_data"]
    
    predictions = model.predict(X_tests)
    
    # Check if predict_proba was called with the exact same inputs
    model.predict_proba.assert_called_once_with(X_tests)
    
    # Check if argmax and label mapping worked
    expected_predictions = np.array(['dog', 'cat', 'bird'])
    np.testing.assert_array_equal(predictions, expected_predictions)