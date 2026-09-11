import os
import pytest
import numpy as np
import tensorflow as tf
from unittest.mock import patch

from src.architecture.litemv import LITEMV 

@pytest.fixture
def dummy_data():
    """
    Creates easy x1, x2, x3 and y data for testing.
    aeon classifiers expect 3D arrays of shape: (n_instances, n_channels, n_timepoints)
    """
    n_instances = 6
    n_channels = 2   
    n_timepoints = 15 
    
    np.random.seed(42)
    x1 = np.random.randn(n_instances, n_channels, n_timepoints)
    x2 = np.random.randn(n_instances, n_channels, n_timepoints)
    x3 = np.random.randn(n_instances, n_channels, n_timepoints)
    
    X_list = [x1, x2, x3]
    y = np.array([0, 1, 0, 1, 0, 1])
    
    return X_list, y


def test_model_initialization_and_build(tmp_path):
    """Verifies that the Keras model compiles correctly with specified shapes."""
    output_dir = str(tmp_path) + "/"
    length_TS = 15
    nb_channels = 2
    n_classes = 2

    litemv_model = LITEMV(
        output_directory=output_dir,
        length_TS=length_TS,
        n_classes=n_classes,
        nb_channels=nb_channels,
        kernel_size=16,
        multivariate=True,
        use_custom_filters=True
    )
    
    model = litemv_model.build_model()
    
    assert isinstance(model, tf.keras.models.Model)
    assert model.input_shape == (None, length_TS, nb_channels)
    assert model.output_shape == (None, litemv_model.n_filters)


@pytest.mark.parametrize("multivariate", [True, False])
@pytest.mark.parametrize("use_custom_filters", [True, False])
def test_hybird_and_inception_variations(tmp_path, multivariate, use_custom_filters):
    """Tests different configurations of structural flags to avoid layer shape mismatches."""
    output_dir = str(tmp_path) + "/"
    
    litemv_instance = LITEMV(
        output_directory=output_dir,
        length_TS=15,
        n_classes=2,
        nb_channels=2,
        kernel_size=16,
        multivariate=multivariate,
        use_custom_filters=use_custom_filters,
    )
    
    model = litemv_instance.build_model()
    assert model is not None


@patch("matplotlib.pyplot.savefig")
def test_fit_functional_run(mock_savefig, tmp_path, dummy_data):
    """Performs a full end-to-end fit mock tracking execution, callbacks, and plots."""
    X_list, y = dummy_data
    xtrain = np.transpose(X_list[0], (0, 2, 1))
    output_dir = str(tmp_path) + "/"
    
    clf = LITEMV(
        output_directory=output_dir,
        length_TS=xtrain.shape[1],
        n_classes=2,
        nb_channels=xtrain.shape[2],
        kernel_size=16, 
        n_epochs=1,
        batch_size=2,
        verbose=False
    )
    
    clf._fit(xtrain, y, xval=xtrain, yval=y)
    
    assert isinstance(clf.model, tf.keras.models.Model)
    assert clf.model.output_shape == (None, 2)
    assert mock_savefig.call_count == 2
    assert os.path.exists(os.path.join(output_dir, "best_model.keras"))