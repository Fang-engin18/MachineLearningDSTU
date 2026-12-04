import numpy as np
import keras
from keras import layers
# Model / data parameters
num_classes = 10
input_shape = (28, 28, 1)

# Load the data and split it between train and test sets
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Scale images to the [0, 1] range
x_train = x_train.astype("float32") / 255
x_test = x_test.astype("float32") / 255
# Make sure images have shape (28, 28, 1)
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)
print("x_train shape:", x_train.shape)
print(x_train.shape[0], "train samples")
print(x_test.shape[0], "test samples")


# convert class vectors to binary class matrices
y_train = keras.utils.to_categorical(y_train, num_classes)
y_test = keras.utils.to_categorical(y_test, num_classes)
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import train_test_split

# Keep the split, initial weights and optimizer fixed across both runs.
indices, val = train_test_split(np.arange(len(y_train)), train_size=12000,
                                test_size=2000, stratify=y_train.argmax(1), random_state=42)
for rate in (0.0, 0.5):
    keras.utils.set_random_seed(42)
    model = keras.Sequential(
        [
            keras.Input(shape=input_shape),
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Flatten(),
            layers.Dropout(rate),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    
    
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(x_train[indices], y_train[indices], validation_data=(x_train[val], y_train[val]),
                        epochs=8, batch_size=128, verbose=2)
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Dropout={rate} val_acc={history.history['val_accuracy'][-1]:.4f} test_acc={accuracy:.4f} test_loss={loss:.4f}")

# The CNN learned its features with labels. K-means sees features only.
encoder = keras.Model(model.inputs, model.layers[-3].output)
train_features = encoder.predict(x_train[indices], verbose=0)
test_features = encoder.predict(x_test, verbose=0)
clusters = MiniBatchKMeans(n_clusters=10, n_init=10, random_state=42).fit(train_features)
print("Test ARI:", adjusted_rand_score(y_test.argmax(1), clusters.predict(test_features)))
