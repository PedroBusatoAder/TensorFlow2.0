import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests

# Get the data!
url =  'https://raw.githubusercontent.com/lazyprogrammer/machine_learning_examples/master/tf2.0/moore.csv'
response = requests.get(url)

if response.status_code == 200:              # If we got the data correctly, the code should be '200'
    file_name = "moore.csv"                  # Define the file name where you want to save the CSV
    with open(file_name, "wb") as file:      # Write the content to the file
        file.write(response.content)

    data = pd.read_csv(file_name, header = None).to_numpy()     # Convert data to numpy array

    print("Data loaded successfully.")

print(data.shape)                           # Our data is a two column array with 162 lines

# Data preparation
x = data[:,0]                               # We get the first column of our array 
x = x.reshape(-1,1)                         # We reshape our array into a double dimension one --> Each element in the single dimension one is now a row in itself
                                            # We need 2Dimnesion arrays for machine learning!
y = data[:,1]                               # For 'y' we just use the second column as it is
print('Done!')  

# Plot the data
plt.scatter(x,y)    
plt.show()                                  # We effectively see that our data is growing exponentialy --> Need to make it linear

# Make our regression model lineal
y = np.log(y)
# Plot the data --> Effectively, we managed to make our model lineal
plt.scatter(x,y)    
plt.show()

# Standardize our data --> We substract the mean to each of our sample values (we do not divide by the Standard Deviation)
x = x - x.mean()

# Let's begin with all the steps
# i) Create our regression model
model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape = (1,)),
    tf.keras.layers.Dense(1, activation = None),
])

# ii) Compile our model
model.compile(
    optimizer=tf.keras.optimizers.SGD(0.001, 0.9),      # First argument is 'Learning Rate' and the second is 'Momentum'
    loss="mse"
)

def schedule(epoch, lr):
    if (epoch >= 50):
        return 0.0001
    return 0.001

scheduler = tf.keras.callbacks.LearningRateScheduler(schedule)

# iii) Train the model
r = model.fit(x,y, epochs = 200, callbacks=[scheduler]) 

# Plot the loss of out model
plt.plot(r.history['loss'], label='loss')
plt.legend()

# Learn about our model
print(model.layers) # We see just the output layer on our terminal
print(model.layers[0].get_weights()) # We can access  the weights of our variables --> Remember we are doing a regression model
a = model.layers[0].get_weights()[0][0,0] # A parameter of our regression equation. 

# See explanation on the video
print('Time to double is:', np.log(2) / a) # We effectively see that it takes aproximately two years to double the amount of transistor
                                           # We know it is in years since when scaled the data, we just substracted the mean and not the standard deviation



