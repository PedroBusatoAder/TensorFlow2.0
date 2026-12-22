# %% --- Imports --- #
import tensorflow as tf
from tensorflow.keras.layers import Input, SimpleRNN, Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import SGD, Adam
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# %% --- Generate our dataset (without noise) --- # 
series = np.sin(0.1*np.arange(200)) #+ np.random.randn(200)*0.1

plt.plot(series)
plt.show()

T = 10
D = 1
X = []
Y = []
for t in range(len(series) - T):
    x = series[t:t+T]
    X.append(x)
    y = series[t+T]
    Y.append(y)

X = np.array(X).reshape(-1, T, D)                               # Reshape X to be of size N x T x D = 190 x 10 x 1
Y = np.array(Y)
N = len(X)

print("X.shape", X.shape, "Y.shape", Y.shape)

# %% --- Generate and train the model --- #
i = Input(shape=(T,D))                                          # Input shape is T x D = (10,1) since we use first 10 values to predict the 11th
x = SimpleRNN(5, activation="relu")(i)                          # M = 5, which is the hidden state size, or in other words, the number of hidden neurons shared in every unfold
x = Dense(1)(x)

model = Model(i,x)
model.compile(
    loss="mse",
    optimizer=Adam(learning_rate=0.1)
)

r = model.fit(
    X[:-N//2], Y[:-N//2],                                       # Remember that for time series, we want to predict the future, so train test split can't be done randomly
    epochs=80,                                                  # Validation set should be future data points, and training set should be points before that
    validation_data=(X[-N//2:],Y[-N//2:])
)

# %% --- Plot loss per iteration --- #
plt.plot(r.history["loss"], label="loss")
plt.plot(r.history["val_loss"], label="val_loss")
plt.legend()
plt.show()

# %% --- Forecasting with the "right" technique --- #
validation_target = Y[-N//2:]
validation_predictions = []

last_x = X[-N//2]                                               # Last train input --> T x D = 10 x 1

while len(validation_predictions) < len(validation_target):
    p = model.predict(last_x.reshape(1,-1,1))[0,0]
    validation_predictions.append(p)
    
    last_x = np.roll(last_x, -1)
    last_x[-1] = p

plt.plot(validation_target, label='forecast target')
plt.plot(validation_predictions, label='forecast prediction')
plt.legend()
# Why does the RNN does not perform as good as the autoregressive model? 
# The RNN has too much flexibility, and being more flexible and general does not mean it will perform better. The autoregressive model is more constrained and has less flexibility, which is a good thing in this case since we are trying to predict a simple function (sinusoidal function).
# Actually, if we were to run this exact same model with activation="None" in the Hidden Layer, we would be turning the RNN into a linear model, just like the autoregressive model. This would get perfect predictions as we saw before with the autoregressive model. 

# %% --- Generate our dataset (with noise) --- # 
series = np.sin(0.1*np.arange(200)) + np.random.randn(200)*0.1

plt.plot(series)
plt.show()

T = 10
D = 1
X = []
Y = []
for t in range(len(series) - T):
    x = series[t:t+T]
    X.append(x)
    y = series[t+T]
    Y.append(y)

X = np.array(X).reshape(-1, T, D)                               # Reshape X to be of size N x T x D = 190 x 10 x 1
Y = np.array(Y)
N = len(X)

print("X.shape", X.shape, "Y.shape", Y.shape)

# %% --- Generate and train the model --- #
i = Input(shape=(T,D))                                          # Input shape is T x D = (10,1) since we use first 10 values to predict the 11th
x = SimpleRNN(5, activation="relu")(i)                          # M = 5, which is the hidden state size, or in other words, the number of hidden neurons shared in every unfold
x = Dense(1)(x)

model = Model(i,x)
model.compile(
    loss="mse",
    optimizer=Adam(learning_rate=0.1)
)

r = model.fit(
    X[:-N//2], Y[:-N//2],                                       # Remember that for time series, we want to predict the future, so train test split can't be done randomly
    epochs=80,                                                  # Validation set should be future data points, and training set should be points before that
    validation_data=(X[-N//2:],Y[-N//2:])
)

# %% --- Plot loss per iteration --- #
plt.plot(r.history["loss"], label="loss")
plt.plot(r.history["val_loss"], label="val_loss")
plt.legend()
plt.show()

# %% --- Forecasting with the "right" technique --- #
validation_target = Y[-N//2:]
validation_predictions = []

last_x = X[-N//2]                                               # Last train input --> T x D = 10 x 1

while len(validation_predictions) < len(validation_target):
    p = model.predict(last_x.reshape(1,-1,1))[0,0]
    validation_predictions.append(p)
    
    last_x = np.roll(last_x, -1)
    last_x[-1] = p

plt.plot(validation_target, label='forecast target')
plt.plot(validation_predictions, label='forecast prediction')
plt.legend()
# And when we add noise to the dataset, the RNN performs even worse than before; it is not able to capture nothing of the underlying pattern of the data.
# Maybe more tuning should be done to the model, but it is very likely that the RNN is just not the right technique for this problem. The autoregressive model is much better suited for this problem, as we saw before.
# Actually, when using ReLu as activation function, the RNN predicts/forecasts always the same value again and again. In other words, it takes the last value and makes it the new prediction (See plot above).
# Another possibility for this behavior is what we call "dying ReLus". This happens when the weights of the model are initialized in a way that makes the ReLu activation function output 0 for all inputs. This can happen when the weights are initialized with a normal distribution with mean 0 and standard deviation 1, which is the default initialization for Keras layers. In this case, the model will not learn anything, since the gradients will be 0 for all inputs. To avoid this, we can initialize the weights with a uniform distribution between -1 and 1, or use a different activation function such as tanh or sigmoid.

# %%
