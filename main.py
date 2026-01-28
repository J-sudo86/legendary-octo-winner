import os
import numpy
from tensorflow import keras, 
from tensorflow.keras.models import load_model
import matplotlib.pyplot

from PIL import ImageOps

# Load and process MNIst

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# reshape + standardize into a 28x28x1 

x_train = x_train.astype("float32")/255.0
x_test = x_test.astype("float32")/255.0

x_train = numpy.expand_dims(x_train, -1)
x_test = numpy.expand_dims(x_test, -1)

num_classes = 10

# create model predictions

def create_model():
    global num_classes

    model = keras.Sequential([
        keras.layers.Input(shape=(28,28,1)),
        keras.layers.Conv2D(32, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.4),
        keras.layers.Dense(num_classes, activation="softmax"),
    ])



    return model

