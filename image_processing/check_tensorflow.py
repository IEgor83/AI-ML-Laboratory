
import tensorflow as tf
import keras

print("TensorFlow version:", tf.__version__)
print("Keras version:", keras.__version__)

print("\nAvailable devices:")

for device in tf.config.list_physical_devices():
    print(device)

print("\nTensorFlow successfully initialized!")
