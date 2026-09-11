import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class LogisticRegression:
    def __init__(
            self,
            num_features,
            max_epochs=500,
            minibatch_size=256,
            validation_size=2 ** 11,
            learning_rate=1e-4,
            patience_lr=5,  
            patience=10,    
    ):       
        self.num_features = num_features
        self.max_epochs = max_epochs
        self.minibatch_size = minibatch_size
        self.validation_size = validation_size
        self.learning_rate = learning_rate
        self.patience_lr = patience_lr
        self.patience = patience

        self.model = None
        self.classes = None
        self.scaler = None
        self.num_classes = None

    def fit(self, x_train, y_train, x_val=None, y_val=None):
        self.classes = np.unique(y_train)
        self.num_classes = len(self.classes)

        num_outputs = self.num_classes if self.num_classes > 2 else 1

        self.scaler = StandardScaler()
        x_train_scaled = self.scaler.fit_transform(x_train)

        self.model = tf.keras.Sequential([
            tf.keras.layers.Dense(num_outputs, input_shape=(self.num_features,))
        ])

        if num_outputs == 1:
            loss_function = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        else:
            loss_function = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

        optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)
        self.model.compile(optimizer=optimizer, loss=loss_function)

        training_size = x_train_scaled.shape[0]
        validation_data = None
        monitor_metric = "loss"
        
        # Double condition : utilisation de x_val/y_val fournis OU création du split
        if x_val is not None and y_val is not None:
            # On met à l'échelle les données de validation avec le scaler fitté sur le train
            x_val_scaled = self.scaler.transform(x_val)
            validation_data = (x_val_scaled, y_val)
            monitor_metric = "val_loss"
            print("Utilisation du set de validation fourni.")
            
        elif self.validation_size is not None and self.validation_size < training_size:
            x_t, x_v, y_t, y_v = train_test_split(
                x_train_scaled, y_train,
                test_size=self.validation_size,
                stratify=y_train
            )
            x_train_scaled, y_train = x_t, y_t
            validation_data = (x_v, y_v)
            monitor_metric = "val_loss"
            print(f"Création d'un set de validation de taille {self.validation_size}.")

        scheduler = tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor_metric,
            factor=0.5,
            patience=self.patience_lr,
            min_lr=1e-8,
            verbose=1
        )
        
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor=monitor_metric,
            patience=self.patience,
            restore_best_weights=True, 
            verbose=1
        )

        self.model.fit(
            x_train_scaled, y_train,
            batch_size=self.minibatch_size,
            epochs=self.max_epochs,
            validation_data=validation_data,
            callbacks=[scheduler, early_stopping],
            verbose=1
        )
        
        return self.model

    def predict_proba(self, x):
        """
        Returns the probability estimates for all classes.
        """
        x_scaled = self.scaler.transform(x)

        logits = self.model.predict(x_scaled, verbose=0)

        if self.num_classes > 2:
            probabilities = tf.nn.softmax(logits).numpy()
        else:
            prob_positive = tf.sigmoid(logits).numpy()
            probabilities = np.hstack([1 - prob_positive, prob_positive])

        return probabilities

    def predict(self, x):
        x_scaled = self.scaler.transform(x)

        yhat = self.model.predict(x_scaled, verbose=0)

        if self.num_classes > 2:
            yhat = self.classes[np.argmax(yhat, axis=1)]
        else:
            yhat = tf.sigmoid(yhat).numpy()
            yhat = np.round(yhat).flatten()

        return yhat