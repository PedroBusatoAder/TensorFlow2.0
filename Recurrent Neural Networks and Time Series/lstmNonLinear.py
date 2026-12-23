# %% --- Imports --- #
from tensorflow.keras.layers import Input, SimpleRNN, GRU, LSTM, Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import SGD, Adam

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# %% --- Make data --- #
series = np.sin((0.1*np.arange(400))**2)                        # Since we square the input argument, the frequency and period of the time series is changing over time, which makes it a non-linear time series. This is a more challenging problem for the RNN to learn.
plt.plot(series)
plt.title("Non-Linear Time Series")
plt.xlabel("Time")
plt.ylabel("Value")
plt.show()

# %% --- Prepare the dataset --- #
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

# %% --- Autoregressive linear model --- #
i = Input(shape=(T,))                                           # Input shape is T x D = (10,1) since we use first 10 values to predict the 11th
x = Dense(1)(i)
model = Model(i,x)
model.compile(
    loss="mse",
    optimizer=Adam(learning_rate=0.01)
)

# %% --- Train the model --- #
r = model.fit(X[:-N//2], Y[:-N//2],                             # Remember that for time series, we want to predict the future, so train test split can't be done randomly
    epochs=80,                                                  # Validation set should be future data points, and training set should be points before that
    validation_data=(X[-N//2:],Y[-N//2:])
)

# %% --- Plot loss per iteration --- #
plt.plot(r.history["loss"], label="loss")
plt.plot(r.history["val_loss"], label="val_loss")
plt.legend()
plt.title("Loss per iteration for autoregressive linear model")
plt.show()

# %% --- One-step Forecast --- #                                # Remeber One-step forecast always uses the real values of the time series to predict the next value, while previous predictions are not used to predict the next value.
validation_target = Y[-N//2:]
validation_predictions = []

i = -N//2

while len(validation_predictions) < len(validation_target):
  p = model.predict(X[i].reshape(1, -1))[0,0] # 1x1 array -> scalar
  i += 1
  
  # update the predictions list
  validation_predictions.append(p)

plt.plot(validation_target, label='forecast target')
plt.plot(validation_predictions, label='forecast prediction')
plt.legend()
# On previous notebooks we saw that one-step forecast worked really well, but this is not the case, most likely because the model is linear while the data isn't

# %% --- Alternate One-step forecast --- #
# We can use the model to predict all the outputs in one go, instead of predicting one output at a time. This is more efficient and also allows us to see how well the model performs on the entire dataset.
# outputs = model.predict(X)
# print(outputs.shape)
# predictions = outputs[:,0]


# %% --- Multi-step Forecast --- #                              # Multi-step forecast uses the previous predictions to predict the next value, which is more realistic since we don't have access to the real values of the time series in the future.
validation_target = Y[-N//2:]
validation_predictions = []

last_x = X[-N//2] 

while len(validation_predictions) < len(validation_target):
  p = model.predict(last_x.reshape(1, -1))[0,0]
  
  validation_predictions.append(p)
  
  last_x = np.roll(last_x, -1)
  last_x[-1] = p

plt.plot(validation_target, label='forecast target')
plt.plot(validation_predictions, label='forecast prediction')
plt.legend()

# %% --- Let's try with a SimpleRNN --- #
X = X.reshape(-1, T, 1)                                         # Reshape our data to make it N x T x D, suitable for an RNN

# %% --- Build the model --- #
i = Input(shape=(T, D))
x = SimpleRNN(10)(i)
x = Dense(1)(x)
model = Model(i, x)
model.compile(
  loss='mse',
  optimizer=Adam(learning_rate=0.05),
)

# %% --- Train the model --- #
r = model.fit(
  X[:-N//2], Y[:-N//2],
  batch_size=32,
  epochs=200,
  validation_data=(X[-N//2:], Y[-N//2:]),
)

# %% --- Plot loss per iteration --- #
plt.plot(r.history["loss"], label="loss")
plt.plot(r.history["val_loss"], label="val_loss")
plt.legend()
plt.title("Loss per iteration for SimpleRNN model")
plt.show()
# The RNN works better than the linear model since it has the flexibility to match the non-linear nature of the data

# %% --- One-step Forecast --- #
outputs = model.predict(X)
print(outputs.shape)
predictions = outputs[:,0]

plt.plot(Y, label='forecast target')
plt.plot(predictions, label='forecast prediction')
plt.title("One-step forecast for SimpleRNN many-to-one model")
plt.legend()
plt.show()

# %% --- Multi-step Forecast --- #
forecast = []
input_ = X[-N//2]
while len(forecast) < len(Y[-N//2:]):
  f = model.predict(input_.reshape(1, T, 1))[0,0]               # Reshape the input_ to N x T x D
  forecast.append(f)

  input_ = np.roll(input_, -1)                                  # Shift the input_ to the left by one time step
  input_[-1] = f

plt.plot(Y[-N//2:], label='targets')
plt.plot(forecast, label='forecast')
plt.title("Multi-step forecast for SimpleRNN many-to-one model")
plt.legend()
plt.show()

# %% --- We will run the same experiment with a LSTM rather than a SimpleRNN --- #
i = Input(shape=(T, D))
x = LSTM(10)(i)
x = Dense(1)(x)
model = Model(i, x)
model.compile(
  loss='mse',
  optimizer=Adam(learning_rate=0.05),
)

# %% --- Train the model --- #
r = model.fit(
  X[:-N//2], Y[:-N//2],
  batch_size=32,
  epochs=200,
  validation_data=(X[-N//2:], Y[-N//2:]),
)

# %% --- Plot loss per iteration --- #
plt.plot(r.history["loss"], label="loss")
plt.plot(r.history["val_loss"], label="val_loss")
plt.legend()
plt.title("Loss per iteration for LSTM model")
plt.show()

# %% --- One-step Forecast --- #
outputs = model.predict(X)
print(outputs.shape)
predictions = outputs[:,0]

plt.plot(Y, label='forecast target')
plt.plot(predictions, label='forecast prediction')
plt.title("One-step forecast for LSTM many-to-one model")
plt.legend()
plt.show()

# %% --- Multi-step Forecast --- #
forecast = []
input_ = X[-N//2]
while len(forecast) < len(Y[-N//2:]):
  f = model.predict(input_.reshape(1, T, 1))[0,0]               # Reshape the input_ to N x T x D
  forecast.append(f)

  input_ = np.roll(input_, -1)                                  # Shift the input_ to the left by one time step
  input_[-1] = f

plt.plot(Y[-N//2:], label='targets')
plt.plot(forecast, label='forecast')
plt.title("Multi-step forecast for LSTM many-to-one model")
plt.legend()
plt.show()