import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder as OHE

class TempCNN:
    """
    1D CNN for Time Series Classification.
    Outputs a 2D Flattened feature vector directly in the base model.
    """
    def __init__(self, output_directory, length_TS, n_classes, nb_channels, 
                 num_filters=64, kernel_size=5, dropout_rate=0.5,
                 batch_size=32, n_epochs=100, verbose=1):
        
        self.output_directory = output_directory
        self.length_TS = length_TS
        self.n_classes = n_classes
        self.nb_channels = nb_channels
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.dropout_rate = dropout_rate
        
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.verbose = verbose
        
        self.model = None
        self.callbacks = []

        if not os.path.exists(self.output_directory):
            os.makedirs(self.output_directory)

    def build_model(self):
        inputs = tf.keras.layers.Input(shape=(self.length_TS, self.nb_channels), name='TempCNN_Input')
        x = inputs
        
        for i in range(3):
            x = tf.keras.layers.Conv1D(filters=self.num_filters, kernel_size=self.kernel_size, padding='same')(x)
            x = tf.keras.layers.BatchNormalization()(x)
            x = tf.keras.layers.Activation('relu')(x)
            x = tf.keras.layers.Dropout(self.dropout_rate)(x)
            
        outputs = tf.keras.layers.Flatten(name='TempCNN_Flatten_Features')(x)
        outputs = tf.keras.layers.Activation('linear', name="TempCNN_Final")(outputs)
        
        return tf.keras.models.Model(inputs=inputs, outputs=outputs, name="TempCNN_Base")
    
    def _fit(self, xtrain: np.ndarray, ytrain: np.ndarray, xval=None, yval=None):
        base_model = self.build_model()
        
        x = tf.keras.layers.Dense(self.n_classes, activation="softmax")(base_model.output)
        self.model = tf.keras.models.Model(inputs=base_model.input, outputs=x)

        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor="loss", factor=0.5, patience=50, min_lr=1e-4
        )
        model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(self.output_directory, "best_model.keras"),
            monitor="loss",
            save_best_only=True,
        )
        self.callbacks = [reduce_lr, model_checkpoint]

        self.model.compile(
            loss="categorical_crossentropy", optimizer="Adam", metrics=["accuracy"]
        )

        ytrain = np.expand_dims(ytrain, axis=1)
        ohe = OHE(sparse_output=False)
        ytrain = ohe.fit_transform(ytrain)

        validation_data = None
        if xval is not None and yval is not None:
            yval = np.expand_dims(yval, axis=1)
            ohe_val = OHE(sparse_output=False) 
            yval = ohe_val.fit_transform(yval)
            validation_data = (xval, yval)

        hist = self.model.fit(
            xtrain,
            ytrain,
            batch_size=self.batch_size,
            epochs=self.n_epochs,
            verbose=self.verbose,
            validation_data=validation_data,
            callbacks=self.callbacks,
        )
        
        plt.figure(figsize=(20, 10))
        plt.plot(hist.history["loss"], lw=3, color="blue", label="Training Loss")
        if validation_data:
            plt.plot(hist.history["val_loss"], lw=3, color="red", label="Validation Loss")
        plt.legend()
        plt.savefig(os.path.join(self.output_directory, "loss.pdf"))
        plt.cla()

        plt.plot(hist.history["accuracy"], lw=3, color="blue", label="Training Accuracy")
        if validation_data:
            plt.plot(hist.history["val_accuracy"], lw=3, color="red", label="Validation Accuracy")
        plt.legend()
        plt.savefig(os.path.join(self.output_directory, "accuracy.pdf"))

        plt.cla()
        plt.clf()
        plt.close() 

        return hist

    # --- NEW METHODS BELOW ---

    def predict_proba(self, X):
        """
        Returns the probability estimates for each class.
        """
        if self.model is None:
            raise ValueError("The model has not been built/trained yet. Please call `_fit` first.")
        
        # Returns an array of shape (n_samples, n_classes) with probabilities
        return self.model.predict(X, batch_size=self.batch_size)

    def predict(self, X):
        """
        Returns the predicted class labels (as integer indices).
        """
        # Grabs the probabilities from predict_proba
        probabilities = self.predict_proba(X)
        
        # Returns the column index (class) with the highest probability for each row (sample)
        return np.argmax(probabilities, axis=1)