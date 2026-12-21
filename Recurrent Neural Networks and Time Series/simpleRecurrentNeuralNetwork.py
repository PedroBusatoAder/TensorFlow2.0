# %% --- Imports --- #
import tensorflow as tf
from tensorflow.keras.layers import Input, SimpleRNN, Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import SGD, Adam
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# %% --- Generate our dataset (with noise) --- # 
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
x = SimpleRNN(5, activation="relu")(i)                                             # M = 5, which is the hidden state size, or in other words, the number of hidden neurons shared in every unfold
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

# %%
