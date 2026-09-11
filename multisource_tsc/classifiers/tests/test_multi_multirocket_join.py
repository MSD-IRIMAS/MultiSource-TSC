import pytest
import numpy as np

from unittest.mock import patch, MagicMock

from src.classifiers.multi_multirocket_join import Multi_MultiRocket_Join

@pytest.fixture
def dummy_data():
    """Generates small dummy arrays simulating time series data and labels."""
    n_train_samples = 15
    n_test_samples = 5
    n_channels = 1
    n_timepoints = 50

    X_trains = [
        np.random.rand(n_train_samples, n_channels, n_timepoints),
        np.random.rand(n_train_samples, n_channels, n_timepoints)
    ]
    X_tests = [
        np.random.rand(n_test_samples, n_channels, n_timepoints),
        np.random.rand(n_test_samples, n_channels, n_timepoints)
    ]
    
    y_train = np.random.choice([0, 1], size=n_train_samples)
    
    return X_trains, y_train, X_tests


def test_init():
    """Tests proper initialization of the wrapper class."""
    model = Multi_MultiRocket_Join(n_jobs=4)
    assert model.n_jobs == 4
    assert model.transformers == []
    assert model.classifier is None
    assert model.y_train is None
    assert model.classes_ is None


@patch('src.classifiers.multi_multirocket_join.MultiRocket') 
@patch('src.classifiers.multi_multirocket_join.make_pipeline') 
def test_fit(mock_make_pipeline, mock_multirocket, dummy_data):
    """Tests the fit method ensuring transformers and classifiers are trained and populated."""
    X_trains, y_train, _ = dummy_data
    n_samples = len(y_train)
    n_dummy_features = 100

    # Mock MultiRocket behavior
    mock_transform_instance = MagicMock()
    mock_transform_instance.fit_transform.return_value = np.random.rand(n_samples, n_dummy_features)
    mock_multirocket.return_value = mock_transform_instance

    # Mock Pipeline behavior
    mock_pipeline_instance = MagicMock()
    mock_make_pipeline.return_value = mock_pipeline_instance

    model = Multi_MultiRocket_Join()
    model.fit(X_trains, y_train)

    # Asserts
    assert len(model.transformers) == len(X_trains)
    assert model.classifier is not None
    assert np.array_equal(model.classes_, np.unique(y_train))
    assert mock_transform_instance.fit_transform.call_count == len(X_trains)
    mock_pipeline_instance.fit.assert_called_once()
    
    fitted_X = mock_pipeline_instance.fit.call_args[0][0]
    assert fitted_X.shape == (n_samples, n_dummy_features * len(X_trains))


@patch('src.classifiers.multi_multirocket_join.MultiRocket')
@patch('src.classifiers.multi_multirocket_join.make_pipeline')
def test_predict(mock_make_pipeline, mock_multirocket, dummy_data):
    """Tests the predict method output routing."""
    X_trains, y_train, X_tests = dummy_data
    n_test_samples = X_tests[0].shape[0]

    mock_transform_instance = MagicMock()
    mock_transform_instance.fit_transform.return_value = np.random.rand(len(y_train), 100)
    mock_transform_instance.transform.return_value = np.random.rand(n_test_samples, 100)
    mock_multirocket.return_value = mock_transform_instance

    mock_pipeline_instance = MagicMock()
    mock_pipeline_instance.predict.return_value = np.random.choice([0, 1], size=n_test_samples)
    mock_make_pipeline.return_value = mock_pipeline_instance

    model = Multi_MultiRocket_Join()
    model.fit(X_trains, y_train) 
    preds = model.predict(X_tests)

    assert len(preds) == n_test_samples
    assert mock_transform_instance.transform.call_count == len(X_tests)
    mock_pipeline_instance.predict.assert_called_once()


@patch('src.classifiers.multi_multirocket_join.MultiRocket')
@patch('src.classifiers.multi_multirocket_join.make_pipeline')
def test_decision_function(mock_make_pipeline, mock_multirocket, dummy_data):
    """Tests the decision_function mapping."""
    X_trains, y_train, X_tests = dummy_data
    n_test_samples = X_tests[0].shape[0]

    mock_transform_instance = MagicMock()
    mock_transform_instance.fit_transform.return_value = np.random.rand(len(y_train), 100)
    mock_transform_instance.transform.return_value = np.random.rand(n_test_samples, 100)
    mock_multirocket.return_value = mock_transform_instance

    mock_pipeline_instance = MagicMock()
    mock_pipeline_instance.decision_function.return_value = np.random.randn(n_test_samples)
    mock_make_pipeline.return_value = mock_pipeline_instance

    model = Multi_MultiRocket_Join()
    model.fit(X_trains, y_train)
    scores = model.decision_function(X_tests)

    assert len(scores) == n_test_samples
    mock_pipeline_instance.decision_function.assert_called_once()