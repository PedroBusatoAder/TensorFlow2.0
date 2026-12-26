import tensorflow as tf

# i) First step was always creating our model!
model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(1,)),                  # We just have a single input in Simple Linear Regression
    tf.keras.layers.Dense(1, activation = None)
])

# ii) Now we need to compile the model --> Decide how we are going to train our model
model.compile(optimizer = tf.keras.optimizers.SGD(0.001, 0.9),
              loss='mse')                                       # Our loss parameter now is the Mean Square Error

# Observations: 
 # Changed the 'optimizer' --> We are using 'Stochastic Gradient Descent' instead of 'adam'

