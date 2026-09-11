import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.preprocessing import OneHotEncoder as OHE

class H_Inception:
    def __init__(
        self,
        output_directory,
        length_TS,
        n_classes,
        nb_channels,
        kernel_size = 40,
        kernel_sizes = [40, 20, 10],
        depth=6,
        batch_size=64,
        n_filters=32,
        n_epochs=1500,
        verbose=True,
        use_residual=True,
        random_state=1,
    ):
        self.output_directory = output_directory

        self.length_TS = length_TS
        self.n_classes = n_classes
        self.nb_channels = nb_channels

        self.verbose = verbose

        self.n_filters = n_filters

        self.kernel_size = kernel_size
        
        self.kernel_sizes = kernel_sizes
        self.depth = depth
        self.batch_size = batch_size
        self.n_epochs = n_epochs

        self.use_residual = use_residual
        self.random_state = random_state

        self.build_model()

    def hybrid_layer(self, input_tensor, input_channels, kernel_sizes=[2,4,8,16,32,64]):
        conv_list = []  

        for kernel_size in kernel_sizes:

            filter_ = np.ones(shape=(kernel_size, input_channels, 1))
            indices_ = np.arange(kernel_size)

            filter_[indices_ % 2 == 0] *= -1

            conv = tf.keras.layers.DepthwiseConv1D(
                kernel_size=kernel_size,
                padding="same",
                use_bias=False,
                depthwise_initializer=tf.keras.initializers.Constant(
                        filter_.tolist()
                    ),
                trainable=False,
                name="hybird-increase-"
                + str(self.keep_track)
                + "-"
                + str(kernel_size),
            )(input_tensor)

            conv_list.append(conv)

            self.keep_track += 1

        for kernel_size in kernel_sizes:

            filter_ = np.ones(shape=(kernel_size, input_channels, 1))
            indices_ = np.arange(kernel_size)

            filter_[indices_ % 2 > 0] *= -1

            conv = tf.keras.layers.DepthwiseConv1D(
                kernel_size=kernel_size,
                padding="same",
                use_bias=False,
                depthwise_initializer=tf.keras.initializers.Constant(
                        filter_.tolist()
                    ),
                trainable=False,
                name="hybird-decrease-" + str(self.keep_track) + "-" + str(kernel_size),
            )(input_tensor)
            conv_list.append(conv)

            self.keep_track += 1

        for kernel_size in kernel_sizes[1:]:

            filter_ = np.zeros(
                shape=(kernel_size + kernel_size // 2, input_channels, 1)
            )

            xmash = np.linspace(start=0, stop=1, num=kernel_size // 4 + 1)[1:].reshape(
                (-1, 1, 1)
            )

            filter_left = xmash**2
            filter_right = filter_left[::-1]

            filter_[0 : kernel_size // 4] = -filter_left
            filter_[kernel_size // 4 : kernel_size // 2] = -filter_right
            filter_[kernel_size // 2 : 3 * kernel_size // 4] = 2 * filter_left
            filter_[3 * kernel_size // 4 : kernel_size] = 2 * filter_right
            filter_[kernel_size : 5 * kernel_size // 4] = -filter_left
            filter_[5 * kernel_size // 4 :] = -filter_right

            conv = tf.keras.layers.DepthwiseConv1D(
                kernel_size=kernel_size + kernel_size // 2,
                padding="same",
                use_bias=False,
                depthwise_initializer=tf.keras.initializers.Constant(
                        filter_.tolist()
                    ),
                trainable=False,
                name="hybird-peeks-" + str(self.keep_track) + "-" + str(kernel_size),
            )(input_tensor)

            conv_list.append(conv)

            self.keep_track += 1

        hybird_layer = tf.keras.layers.Concatenate(axis=2)(conv_list)
        hybird_layer = tf.keras.layers.Activation(activation="relu")(hybird_layer)

        return hybird_layer


    def _inception_module(self, input_tensor, stride=1, activation='linear',use_hybrid_layer=False):
        
        if int(input_tensor.shape[-1]) > 1:
            input_inception = tf.keras.layers.Conv1D(filters=self.n_filters, kernel_size=1,
                                                  padding='same', activation=activation, use_bias=False)(input_tensor)
        else:
            input_inception = input_tensor

        conv_list = []

        for kernel_size in self.kernel_sizes:
            conv_list.append(tf.keras.layers.Conv1D(filters=self.n_filters, kernel_size=kernel_size,
                                                 strides=stride, padding='same', activation=activation, use_bias=False)(
                input_inception))

        max_pool_1 = tf.keras.layers.MaxPool1D(pool_size=3, strides=stride, padding='same')(input_tensor)

        conv_6 = tf.keras.layers.Conv1D(filters=self.n_filters, kernel_size=1,
                                     padding='same', activation=activation, use_bias=False)(max_pool_1)

        conv_list.append(conv_6)

        if use_hybrid_layer:

            self.hybrid = self.hybrid_layer(input_tensor=input_tensor,input_channels=input_tensor.shape[-1])
            conv_list.append(self.hybrid)

        x = tf.keras.layers.Concatenate(axis=2)(conv_list)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation(activation='relu')(x)

        return x

    def _shortcut_layer(self, input_tensor, out_tensor):

        shortcut_y = tf.keras.layers.Conv1D(filters=int(out_tensor.shape[-1]), kernel_size=1,
                                         padding='same', use_bias=False)(input_tensor)
        shortcut_y = tf.keras.layers.BatchNormalization()(shortcut_y)

        x = tf.keras.layers.Add()([shortcut_y, out_tensor])
        x = tf.keras.layers.Activation('relu')(x)

        return x

    def build_model(self):
        self.keep_track = 0

        input_shape = (self.length_TS, self.nb_channels)

        input_layer = tf.keras.layers.Input(input_shape)

        x = input_layer
        input_res = input_layer

        for d in range(self.depth):

            if d == 0:
                x = self._inception_module(input_tensor=x,use_hybrid_layer=True)
            else:
                x = self._inception_module(input_tensor=x)

            if self.use_residual and d % 3 == 2:
                x = self._shortcut_layer(input_res, x)
                input_res = x

        gap_layer = tf.keras.layers.GlobalAveragePooling1D()(x)

        return tf.keras.models.Model(inputs=input_layer, outputs=gap_layer)

    def _fit(self, xtrain: np.ndarray, ytrain: np.ndarray, xval=None, yval=None):

        base_model = self.build_model()
        x = tf.keras.layers.Dense(self.n_classes, activation="softmax")(base_model.output)
        
        self.model = tf.keras.models.Model(inputs=base_model.input, outputs=x)

        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='loss', factor=0.5, patience=50,
                                                      min_lr=0.0001)

        file_path = self.output_directory + 'best_model.hdf5'

        model_checkpoint = tf.keras.callbacks.ModelCheckpoint(filepath=file_path, monitor='loss',
                                                           save_best_only=True)

        self.callbacks = [reduce_lr, model_checkpoint]

        self.model.compile(
            loss="categorical_crossentropy", optimizer="Adam", metrics=["accuracy"]
        )

        ytrain = np.expand_dims(ytrain, axis=1)
        ohe = OHE(sparse_output=False)
        ytrain = ohe.fit_transform(ytrain)

        if xval is not None and yval is not None:
            yval = np.expand_dims(yval, axis=1)
            ohe = OHE(sparse_output=False)
            yval = ohe.fit_transform(yval)

            hist = self.model.fit(
                    xtrain,
                    ytrain,
                    batch_size=self.batch_size,
                    epochs=self.n_epochs,
                    verbose=self.verbose,
                    validation_data=(xval, yval),
                    callbacks=self.callbacks,
                )
        else:
            hist = self.model.fit(
                    xtrain,
                    ytrain,
                    batch_size=self.batch_size,
                    epochs=self.n_epochs,
                    verbose=self.verbose,
                    callbacks=self.callbacks,
                )
        
        plt.figure(figsize=(20, 10))
        plt.plot(hist.history["loss"], lw=3, color="blue", label="Training Loss")

        if xval is not None and yval is not None:
            plt.plot(
                    hist.history["val_loss"], lw=3, color="red", label="Validation Loss"
                )

        plt.legend()
        plt.savefig(self.output_directory + "loss.pdf")
        plt.cla()

        plt.plot(
            hist.history["accuracy"], lw=3, color="blue", label="Training Accuracy"
        )

        if xval is not None and yval is not None:
            plt.plot(
                    hist.history["val_accuracy"],
                    lw=3,
                    color="red",
                    label="Validation Accuracy",
                )

        plt.legend()
        plt.savefig(self.output_directory + "accuracy.pdf")

        plt.cla()
        plt.clf()

        tf.keras.backend.clear_session()
