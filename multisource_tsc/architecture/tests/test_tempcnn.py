import pytest
import tensorflow as tf

from src.architecture.tempcnn import TempCNN

@pytest.fixture
def temp_cnn_config():
    """Fixture to provide a standard set of parameters for testing."""
    return {
        "output_directory": "/tmp/test_dir",
        "length_TS": 100, 
        "n_classes": 10,
        "nb_channels": 3,
        "num_filters": 32,
        "kernel_size": 3,
        "dropout_rate": 0.3
    }

@pytest.fixture
def temp_cnn_instance(temp_cnn_config):
    """Fixture to instantiate the TempCNN class."""
    return TempCNN(**temp_cnn_config)

def test_initialization(temp_cnn_instance, temp_cnn_config):
    """Test that the class initializes attributes correctly."""
    assert temp_cnn_instance.output_directory == temp_cnn_config["output_directory"]
    assert temp_cnn_instance.length_TS == temp_cnn_config["length_TS"]
    assert temp_cnn_instance.n_classes == temp_cnn_config["n_classes"]
    assert temp_cnn_instance.nb_channels == temp_cnn_config["nb_channels"]
    assert temp_cnn_instance.num_filters == temp_cnn_config["num_filters"]
    assert temp_cnn_instance.kernel_size == temp_cnn_config["kernel_size"]
    assert temp_cnn_instance.dropout_rate == temp_cnn_config["dropout_rate"]

def test_build_model_type_and_name(temp_cnn_instance):
    """Test that build_model returns a properly named Keras Model."""
    model = temp_cnn_instance.build_model()
    
    assert isinstance(model, tf.keras.models.Model)
    assert model.name == "TempCNN_Base"

def test_model_shapes(temp_cnn_instance, temp_cnn_config):
    """Test the input and expected output shapes of the built model."""
    model = temp_cnn_instance.build_model()
    
    expected_input_shape = (None, temp_cnn_config["length_TS"], temp_cnn_config["nb_channels"])
    assert model.input_shape == expected_input_shape
    
    expected_output_features = temp_cnn_config["length_TS"] * temp_cnn_config["num_filters"]
    expected_output_shape = (None, expected_output_features)
    assert model.output_shape == expected_output_shape

def test_layer_structure(temp_cnn_instance):
    """Test the specific layer architecture mentioned in the docstrings."""
    model = temp_cnn_instance.build_model()
    
    assert model.layers[-1].name == "TempCNN_Final"
    
    assert model.layers[-2].name == "TempCNN_Flatten_Features"
    
    assert isinstance(model.layers[-2], tf.keras.layers.Flatten)

def test_forward_pass(temp_cnn_instance, temp_cnn_config):
    """Test that the model can process a dummy batch of data without crashing."""
    model = temp_cnn_instance.build_model()
    
    batch_size = 4
    length_ts = temp_cnn_config["length_TS"]
    nb_channels = temp_cnn_config["nb_channels"]
    
    dummy_input = tf.random.normal((batch_size, length_ts, nb_channels))
    
    output = model(dummy_input)
    
    expected_features = length_ts * temp_cnn_config["num_filters"]
    assert output.shape == (batch_size, expected_features)