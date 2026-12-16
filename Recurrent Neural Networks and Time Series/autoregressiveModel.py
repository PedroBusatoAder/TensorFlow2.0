# %% --- Imports --- #
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import SGD, Adam
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# %% --- Generate synthetic dataset --- #
series = np.sin(0.1*np.arange(200))                             # 0.1 is what we call "Angular Frequency" while np.arange(200) represents the 200 timepoints then aranged in 190 windows
plt.plot(series)
plt.show()

T = 10                                                          # We will use 10 previous timesteps to predict the following one
X = []
Y = []

for t in range(len(series) - T):
    x = series[t:t+T]
    X.append(x)
    y = series[t+T]
    Y.append(y)

X = np.array(X).reshape(-1, T)
Y = np.array(Y)
N = len(X)
print("X.shape", X.shape, "Y.shape", Y.shape)
print(X)

# %% --- Generate and train the model --- #
i = Input(shape=(T,))
x = Dense(1)(i)
model = Model(i,x)
model.compile(
    loss='mse',
    optimizer=Adam(learning_rate=0.1)
)

r = model.fit(
    X[:-N//2], Y[:-N//2],                                       # We can't do train_test_split randomly since we need to predict the future and can't with points within this future
    epochs=80,                                                  # If we do that, that would cause data leakage
    validation_data=(X[-N//2:], Y[-N//2:])                      # We train the model with the first half of data, and validate with the second half (Check personal notes for more details)
)                                                               # We are using real data for validating rather than using our own previous predictions. It is not wrong since we are not trying to forecast yet
# %% --- Plot loss per iteration --- #
plt.plot(r.history['loss'], label = 'loss')
plt.plot(r.history['val_loss'], label = 'val_loss')
plt.legend()
plt.show()

# %% --- Forecasting with the "wrong" technique --- #
validation_target = Y[-N//2:]
validation_predictions = []

i = -N//2

while len(validation_predictions) < len(validation_target):
    p = model.predict(X[i].reshape(1,-1))[0,0]                  # We need X[i] to be a two-dimensional array, hence, the reshape
    i += 1                                                      # We then index [0,0] of model.predict() function since it returns an NxK array (in this case 1x1) so we need to just get the scalar
    validation_predictions.append(p)                            # Why "wrong" technique? See we are making predictions using real data rather than our own previous predictions

plt.plot(validation_target, label='forecast target')
plt.plot(validation_predictions, label='forecast prediction')
plt.legend()


# %% --- Forecasting with the "right" technique --- #
validation_target = Y[-N//2:]
validation_predictions = []

last_x = X[-N//2]

while len(validation_predictions) < len(validation_target):
    p = model.predict(last_x.reshape(1,-1))[0,0]
    validation_predictions.append(p)

    last_x = np.roll(last_x, -1)                                # Change here! We shift values of the array to the left, replacing the first value with a new one (the new prediction)
    last_x[-1] = p

plt.plot(validation_target, label='forecast target')
plt.plot(validation_predictions, label='forecast prediction')
plt.legend()
# Graph shows that using the "right" forecasting technique yields perfect results too

# %% --- But what happens if we add noise? --- #
series = np.sin(0.1*np.arange(200)) + np.random.randn(200)*0.1
plt.plot(series)
plt.show()

T = 10                                                          # We will use 10 previous timesteps to predict the following one
X = []
Y = []

for t in range(len(series) - T):
    x = series[t:t+T]
    X.append(x)
    y = series[t+T]
    Y.append(y)

X = np.array(X).reshape(-1, T)
Y = np.array(Y)
N = len(X)
print("X.shape", X.shape, "Y.shape", Y.shape)

i = Input(shape=(T,))
x = Dense(1)(i)
model = Model(i,x)
model.compile(
    loss='mse',
    optimizer=Adam(learning_rate=0.1)
)

r = model.fit(
    X[:-N//2], Y[:-N//2],                                       # We can't do train_test_split randomly since we need to predict the future and can't with points within this future
    epochs=80,                                                  # If we do that, that would cause data leakage
    validation_data=(X[-N//2:], Y[-N//2:])                      # We train the model with the first half of data, and validate with the second half (Check personal notes for more details)
)

plt.plot(r.history['loss'], label = 'loss')
plt.plot(r.history['val_loss'], label = 'val_loss')
plt.legend()
plt.show()

# %% --- Forecasting with the "wrong" technique (with noise) --- #
validation_target = Y[-N//2:]
validation_predictions = []

i = -N//2

while len(validation_predictions) < len(validation_target):
    p = model.predict(X[i].reshape(1,-1))[0,0]                  # We need X[i] to be a two-dimensional array, hence, the reshape
    i += 1                                                      # We then index [0,0] of model.predict() function since it returns an NxK array (in this case 1x1) so we need to just get the scalar
    validation_predictions.append(p)                            # Why "wrong" technique? See we are making predictions using real data rather than our own previous predictions

plt.plot(validation_target, label='forecast target')
plt.plot(validation_predictions, label='forecast prediction')
plt.legend()

# %% --- Forecasting with the "right" technique (with noise) --- #
validation_target = Y[-N//2:]
validation_predictions = []

last_x = X[-N//2]

while len(validation_predictions) < len(validation_target):
    p = model.predict(last_x.reshape(1,-1))[0,0]
    validation_predictions.append(p)

    last_x = np.roll(last_x, -1)                                # Change here! We shift values of the array to the left, replacing the first value with a new one (the new prediction)
    last_x[-1] = p

plt.plot(validation_target, label='forecast target')
plt.plot(validation_predictions, label='forecast prediction')
plt.legend()
# Now the graph shows that using the "right" forecasting technique is not as good as using the "wrong" one 
