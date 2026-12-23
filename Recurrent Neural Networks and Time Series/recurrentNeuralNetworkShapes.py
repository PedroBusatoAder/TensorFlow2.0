# %% --- Imports --- #
from tensorflow.keras.layers import Input, SimpleRNN, Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import SGD, Adam

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# %% --- Make some data --- # 
N = 1                                                           # Just a single sample
T = 10                                                          # Sequence of length 10
D = 3                                                           # Number of features
M = 5                                                           # Number of hidden units
K = 2                                                           # Number of classes
X = np.random.randn(N, T, D)                                    # Generate input data

# %% --- Build the model --- #
i = Input(shape=(T,D))                                          # Input shape is T x D = (10, 3)
x = SimpleRNN(M)(i)                                             # RNN layer with M=5 hidden units
x = Dense(K)(x)                                                 # Output layer with K=2 classes, but not using Softmax but rather linear activations
model = Model(inputs=i, outputs=x)                              # Create the model

# %% --- Make a random prediction --- #
yHat = model.predict(X)                                         # Make a prediction but there has been no training so we are using random weights. Just to check the shape of the output is correct. 
print(yHat)                                                     # The output shape is (N, K) = (1, 2) since K = 2

# %% --- Model summary --- #
model.summary()

# %% --- Understanding the shape of the RNN and its weights --- #
model.layers[1].get_weights()
a,b,c = model.layers[1].get_weights()                           # Get the weights of the RNN layer
print(a.shape, b.shape, c.shape)                                # The shapes of the weights are (D, M), (M, M), (M,) = (3, 5), (5, 5), (5,)
# a.shape is (D, M) = (3, 5) which is the input-to-input weights connecting the three input features to the five hidden neurons
# b.shape is (M, M) = (5, 5) which is the hidden-to-hidden weights (also called recurrent weights) connecting the five hidden neurons to themselves at the following time step
# c.shape is (M,) = (5,) which is the bias weight vector for the five hidden neurons
d, e = model.layers[2].get_weights()                            # Get the weights of the RNN layer
print(d.shape, e.shape) 
# d.shape is (M, K) = (5, 2) which is the hidden-to-output weights connecting the five hidden neurons to the two output neurons
# e.shape is (K,) = (2,) which is the bias weight vector for the two output neurons

# %% -- Assigning weights --- #
Wx, Wh, bh = model.layers[1].get_weights()                      # Get the weights of the RNN layer
Wo, bo = model.layers[2].get_weights()                          # Get the weights of the RNN layer

# %% --- Manual RNN calculation --- #
h_last = np.zeros(M)                                            # Initialize the hidden state to zeros
x = X[0]                                                        # Get the first and only sample of the input data we previously generated
yhats = []                                                      

for t in range(T):                                              # Loop over the time steps, which in this case is T=10
    h = np.tanh(x[t].dot(Wx) + h_last.dot(Wh) + bh)             # Calculate the hidden state at time step t
    yhat = h.dot(Wo) + bo                                       # Calculate the output at time step t. We are using linear activation function
    yhats.append(yhat)                                          # Append the output to the list of outputs
    h_last = h                                                  # Update the hidden state for the next time step

print(yhats[-1])                                                # Print the last output, which is the output at time step T=10. This is what we refer to as many-to-one RNN, since we are using the last output as the final output of the RNN. 
                                                                # If the math is correct, this output should be the same as the output of the model.predict(X) function, since we are using the same weights and inputs.
                                                                
# Quick note on yhats: 
# yhats is a list of length T=10, one per time step (T=10)
# Each element is a numpy array of shape (K,) = (2,) since K=2. Each element of yhats corresponds to the output at each time step t. 
# The last element of yhats is the final output of the RNN, which is what we refer to as many-to-one RNN, since we are using the last output as the final output of the RNN.
# At t = 0, the output is based on the first input x[0] and the initial hidden state h_last = 0.
# At t = 1, the output is based on the second input x[1] and the hidden state h_last = h[0], which was calculated at t = 0.
# At t = 9, the output is based on the last input x[9] and the hidden state h_last = h[8], which was calculated at t = 8, based on the previous inputs x[0] to x[8]. This is what we refer to as the recurrent nature of RNNs, since the hidden state is updated at each time step based on the previous hidden state and the current input.

# %%
