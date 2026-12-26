import tensorflow as tf
from sklearn.datasets import load_breast_cancer  #Scikit-learn es una biblioteca de Python que proporciona acceso a algoritmos y datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np

data = load_breast_cancer()
x_train, x_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.33)

# We have 188 registers and 30 columns
print(x_test.shape)

N, D = x_train.shape             
print(N,D)

model = tf.keras.models.Sequential([                        # We learn why we use the Keras API later on the course
    tf.keras.layers.Input(shape=(D,)),
    tf.keras.layers.Dense(1, activation='sigmoid'),         # 1  since we have just one output
])                                                          # We use an Activation function since we are dealing with a Classification Model

model.compile(optimizer='adam',
                loss='binary_crossentropy',
                metrics=['accuracy']
)

p = model.predict(x_test)                                   # We see our probabilities, which remember show the chances of the tumor being malign
# print(p) 

p = np.round(p).flatten()

print('Manually calculated accuracy:', np.mean(p == y_test)) # We compare the model's predictions with the actual values.
print('Evaluate output:', model.evaluate(x_test, y_test))



