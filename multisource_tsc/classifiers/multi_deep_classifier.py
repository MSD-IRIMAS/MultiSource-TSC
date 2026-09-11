import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import OneHotEncoder as OHE

from src.architecture.litemv import LITEMV
from src.architecture.hinception import H_Inception
from src.architecture.tempcnn import TempCNN

class MultiClassifier():
    def __init__(
        self,
        output_directory,
        modalities_config,
        n_classes,
        best_file_name,
        model_name,
        init_file_name=None,
        n_classifiers=5,
        batch_size=64,
        n_filters=32,
        n_epochs=1500,
        verbose=True,
        use_custom_filters=True,
        use_dilation=True,
        use_multiplexing=True,
        use_validation=False,
        random_state=1,
    ):
        self.output_directory = output_directory
        self.modalities_config = modalities_config
        self.modality_names = list(modalities_config.keys()) 
        self.n_classes = n_classes
        self.model_name = model_name
        self.best_file_name = best_file_name
        self.init_file_name = init_file_name
        self.n_classifiers = n_classifiers
        self.batch_size = batch_size
        self.n_filters = n_filters
        self.n_epochs = n_epochs
        self.verbose = verbose
        self.use_custom_filters = use_custom_filters
        self.use_dilation = use_dilation
        self.use_multiplexing = use_multiplexing
        self.use_validation = use_validation
        self.random_state = random_state

        self.build_model()

    def build_model(self):
        self.sub_classifiers = {}
        self.input_layers = []
        gaps = []

        for mod_name in self.modality_names:
            config = self.modalities_config[mod_name]
            mod_dir = os.path.join(self.output_directory, mod_name)
            
            # Automatically unpack the tuple provided by dataset_info
            length_TS, nb_channels = config['input_shape']
            
            if self.model_name == "lite":
                cls = LITEMV(
                    output_directory=mod_dir,
                    length_TS=length_TS,
                    n_classes=self.n_classes,
                    nb_channels=nb_channels
                )
            elif self.model_name == "H-Inception": 
                cls = H_Inception(
                    output_directory=mod_dir,
                    length_TS=length_TS,
                    n_classes=self.n_classes,
                    nb_channels=nb_channels
                )
            elif self.model_name == "tempcnn":
                cls = TempCNN(
                    output_directory=mod_dir,
                    length_TS=length_TS,
                    n_classes=self.n_classes,
                    nb_channels=nb_channels
                )
            else:
                cls = None
                
            self.sub_classifiers[mod_name] = cls

            # Create Input Layer
            input_layer = tf.keras.layers.Input(
                shape=(length_TS, nb_channels), 
                name=f'Input_{mod_name.upper()}'
            )
            self.input_layers.append(input_layer)

            # Extract and Pool Features
            if cls is not None:
                model_full = cls.build_model()
                model_full._name = f"{self.model_name}_{mod_name.upper()}"

                feature_extractor = tf.keras.Model(
                    inputs=model_full.input, 
                    outputs=model_full.layers[-3].output,
                    name=f"Feature_Extractor_{mod_name.upper()}"
                )

                gap_seq = feature_extractor(input_layer)
                gap = tf.keras.layers.GlobalAveragePooling1D(name=f'Pool_{mod_name.upper()}')(gap_seq)
                gaps.append(gap)

        # Fusion Layer
        if len(gaps) > 1:
            x = tf.keras.layers.Concatenate(axis=-1, name='Concatenated_Features')(gaps)
        elif len(gaps) == 1:
            x = gaps[0]
        else:
            raise ValueError("No supported models were successfully built.")
            
        x = tf.keras.layers.BatchNormalization(name='Batch_Norm_Fusion')(x)

        output_layer = tf.keras.layers.Dense(
            units=self.n_classes, activation="softmax", name="Multi_" + self.model_name + "_Output"
        )(x)
        
        self.model = tf.keras.models.Model(
            inputs=self.input_layers, 
            outputs=output_layer,
            name="Multi_" + self.model_name + "_Model"
        )

        self.model.compile(loss="categorical_crossentropy", optimizer="Adam", metrics=["accuracy"])
        self.model.summary()

        if self.init_file_name:
            save_name = self.init_file_name if self.init_file_name.endswith('.weights.h5') else self.init_file_name + '.weights.h5'
            self.model.save_weights(os.path.join(self.output_directory, save_name))

        monitor_metric = "val_loss" if self.use_validation else "loss"
        best_name = self.best_file_name if self.best_file_name.endswith('.keras') else self.best_file_name + '.keras'

        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor_metric, factor=0.5, patience=50, min_lr=1e-4
        )
        model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(self.output_directory, best_name),
            monitor=monitor_metric, save_best_only=True,
        )
        
        self.callbacks = [reduce_lr, model_checkpoint]
        return self.model
    
    def fit(self, X_train_dict, ytrain, X_val_dict=None, yval=None):
        if len(ytrain.shape) == 1:
            ytrain = np.expand_dims(ytrain, axis=1)
            ytrain = OHE(sparse_output=False).fit_transform(ytrain)

        train_inputs = [X_train_dict[mod] for mod in self.modality_names]

        val_data = None
        if self.use_validation and X_val_dict is not None and yval is not None:
            y_val_processed = yval
            if yval.ndim == 1:
                y_val_processed = OHE(sparse_output=False).fit_transform(yval.reshape(-1, 1))
            val_inputs = [X_val_dict[mod] for mod in self.modality_names]
            val_data = (val_inputs, y_val_processed)

        hist = self.model.fit(
            x=train_inputs, 
            y=ytrain,
            batch_size=self.batch_size,
            epochs=self.n_epochs,
            verbose=self.verbose,
            validation_data=val_data,
            callbacks=self.callbacks
        )
        
        plt.figure(figsize=(20, 10))
        plt.plot(hist.history["loss"], lw=3, color="blue", label="Training Loss")
        if val_data is not None:
            plt.plot(hist.history["val_loss"], lw=3, color="red", label="Validation Loss")
        plt.legend()
        plt.savefig(os.path.join(self.output_directory, "loss.pdf"))
        plt.cla()

        plt.plot(hist.history["accuracy"], lw=3, color="blue", label="Training Accuracy")
        if val_data is not None:
            plt.plot(hist.history["val_accuracy"], lw=3, color="red", label="Validation Accuracy")
        plt.legend()
        plt.savefig(os.path.join(self.output_directory, "accuracy.pdf"))
        plt.cla()
        plt.clf()
        plt.close()

        tf.keras.backend.clear_session()
        
    def predict_proba(self, X_dict):
        inputs = {f"Input_{mod.upper()}": X_dict[mod] for mod in self.modality_names}
        return self.model.predict(inputs)