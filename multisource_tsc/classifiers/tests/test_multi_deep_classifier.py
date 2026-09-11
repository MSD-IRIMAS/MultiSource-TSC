import os
import pytest
import numpy as np
import tensorflow as tf
from unittest.mock import patch

from src.classifiers.multi_deep_classifier import MultiClassifier

def create_mock_keras_model(length_TS, nb_channels):
    """
    Creates a tiny, valid Keras model to mock the sub-classifiers.
    """
    inp = tf.keras.layers.Input(shape=(length_TS, nb_channels))

    x = tf.keras.layers.Conv1D(filters=4, kernel_size=1, padding='same')(inp)

    out = tf.keras.layers.Dense(2)(x)
    return tf.keras.Model(inputs=inp, outputs=out)

class MockModelClass:
    """A mock class to replace LITEMV / H_Inception / TempCNN during tests."""
    def __init__(self, output_directory, length_TS, n_classes, nb_channels):
        self.length_TS = length_TS
        self.nb_channels = nb_channels

    def build_model(self):
        return create_mock_keras_model(self.length_TS, self.nb_channels)

@pytest.fixture
def modalities_config():
    return {
        'eeg': {'input_shape': (100, 19), 'kernel_size': 3},
        'ecg': {'input_shape': (50, 1), 'kernel_size': 5}
    }

@pytest.fixture
def dummy_data(modalities_config):
    batch_size = 10
    n_classes = 3
    
    X_train = {
        mod: np.random.rand(batch_size, conf['input_shape'][0], conf['input_shape'][1])
        for mod, conf in modalities_config.items()
    }

    y_train = np.random.randint(0, n_classes, size=(batch_size,))
    y_train[:n_classes] = np.arange(n_classes) 
    
    X_val = {
        mod: np.random.rand(batch_size, conf['input_shape'][0], conf['input_shape'][1])
        for mod, conf in modalities_config.items()
    }
    
    y_val = np.random.randint(0, n_classes, size=(batch_size,))
    y_val[:n_classes] = np.arange(n_classes) 
    
    return X_train, y_train, X_val, y_val


@patch('src.classifiers.multi_deep_classifier.LITEMV', new=MockModelClass)
def test_build_model_lite(tmp_path, modalities_config):
    """Test if the model properly builds and concatenates the 'lite' sub-models."""
    
    clf = MultiClassifier(
        output_directory=str(tmp_path),
        modalities_config=modalities_config,
        n_classes=3,
        best_file_name="best_lite.keras",
        model_name="lite" 
    )
    
    assert clf.model is not None
    assert clf.model.loss == "categorical_crossentropy"
    
    assert len(clf.model.inputs) == 2
    assert clf.model.inputs[0].shape[1:] == tf.TensorShape([100, 19])
    assert clf.model.inputs[1].shape[1:] == tf.TensorShape([50, 1])
    
    assert clf.model.outputs[0].shape[-1] == 3

@patch('src.classifiers.multi_deep_classifier.LITEMV', new=MockModelClass)
def test_fit_saves_plots_and_weights(tmp_path, modalities_config, dummy_data):
    """Test the training lifecycle, checking if callbacks trigger and files are saved."""
    X_train, y_train, X_val, y_val = dummy_data
    
    clf = MultiClassifier(
        output_directory=str(tmp_path),
        modalities_config=modalities_config,
        n_classes=3,
        best_file_name="best_model.keras",
        init_file_name="init_weights", 
        model_name="lite", 
        n_epochs=1, 
        batch_size=2
    )
    
    assert os.path.exists(tmp_path / "init_weights.weights.h5")
    
    clf.fit(X_train_dict=X_train, ytrain=y_train, X_val_dict=X_val, yval=y_val)
    
    assert os.path.exists(tmp_path / "loss.pdf")
    assert os.path.exists(tmp_path / "accuracy.pdf")
    assert os.path.exists(tmp_path / "best_model.keras")

@patch('src.classifiers.multi_deep_classifier.LITEMV', new=MockModelClass)
def test_predict_proba(tmp_path, modalities_config, dummy_data):
    """Test inference output shapes."""
    X_train, y_train, _, _ = dummy_data
    
    clf = MultiClassifier(
        output_directory=str(tmp_path),
        modalities_config=modalities_config,
        n_classes=3,
        best_file_name="best_model.keras",
        model_name="lite" 
    )
    
    preds = clf.predict_proba(X_train)
    
    # Check shape: (batch_size, n_classes) -> (10, 3)
    assert preds.shape == (10, 3)
    np.testing.assert_allclose(np.sum(preds, axis=-1), 1.0, rtol=1e-5)

def test_unsupported_model_raises_error(tmp_path, modalities_config):
    """Test that an invalid model string raises a ValueError."""
    
    with pytest.raises(ValueError, match="No supported models were successfully built."):
        MultiClassifier(
            output_directory=str(tmp_path),
            modalities_config=modalities_config,
            n_classes=3,
            best_file_name="best_model.keras",
            model_name="unsupported_model_type"
        )