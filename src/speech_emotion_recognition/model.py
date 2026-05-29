from __future__ import annotations


def build_cnn_model(
    *,
    input_shape: tuple[int, int],
    num_classes: int,
    learning_rate: float = 1e-3,
    dropout_rate: float = 0.2,
):
    try:
        import tensorflow as tf
        import tensorflow.keras.layers as layers
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for training. Install with: pip install -e .[training]"
        ) from exc

    model = tf.keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv1D(512, kernel_size=5, strides=1, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPool1D(pool_size=5, strides=2, padding="same"),
            layers.Conv1D(512, kernel_size=5, strides=1, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPool1D(pool_size=5, strides=2, padding="same"),
            layers.Dropout(dropout_rate),
            layers.Conv1D(256, kernel_size=5, strides=1, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPool1D(pool_size=5, strides=2, padding="same"),
            layers.Conv1D(256, kernel_size=3, strides=1, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPool1D(pool_size=5, strides=2, padding="same"),
            layers.Dropout(dropout_rate),
            layers.Conv1D(128, kernel_size=3, strides=1, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPool1D(pool_size=3, strides=2, padding="same"),
            layers.Dropout(dropout_rate),
            layers.Flatten(),
            layers.Dense(512, activation="relu"),
            layers.BatchNormalization(),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])
    return model
