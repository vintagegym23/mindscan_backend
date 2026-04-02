# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers
# import matplotlib.pyplot as plt

# # --- Configuration ---
# DATA_DIR = 'data'
# IMG_HEIGHT = 48
# IMG_WIDTH = 48
# BATCH_SIZE = 32
# NUM_CLASSES = 7  # angry, disgust, fear, happy, sad, surprise, neutral
# EPOCHS = 20      # Start with 20; you can increase this later
# MODEL_SAVE_PATH = 'mindscan_emotion_model.h5'
# # --- End Configuration ---

# def load_data():
#     """Load train, validation, and test datasets from the 'data' directory."""
#     print("Loading datasets...")
    
#     # Create the training dataset
#     train_dataset = tf.keras.utils.image_dataset_from_directory(
#         os.path.join(DATA_DIR, 'train'),
#         validation_split=None,  # No split needed, we have a 'train' folder
#         seed=123,
#         image_size=(IMG_HEIGHT, IMG_WIDTH),
#         batch_size=BATCH_SIZE,
#         color_mode='grayscale'  # Crucial for FER-2013
#     )
    
#     # Create the validation dataset
#     validation_dataset = tf.keras.utils.image_dataset_from_directory(
#         os.path.join(DATA_DIR, 'validation'),
#         validation_split=None, # No split needed, we have a 'validation' folder
#         seed=123,
#         image_size=(IMG_HEIGHT, IMG_WIDTH),
#         batch_size=BATCH_SIZE,
#         color_mode='grayscale'
#     )
    
#     # Create the test dataset
#     test_dataset = tf.keras.utils.image_dataset_from_directory(
#         os.path.join(DATA_DIR, 'test'),
#         validation_split=None, # No split needed, we have a 'test' folder
#         seed=123,
#         image_size=(IMG_HEIGHT, IMG_WIDTH),
#         batch_size=BATCH_SIZE,
#         color_mode='grayscale'
#     )
    
#     # Print the class names (should match our labels)
#     class_names = train_dataset.class_names
#     print(f"Classes found: {class_names}")
    
#     # Optimize performance
#     AUTOTUNE = tf.data.AUTOTUNE
#     train_dataset = train_dataset.cache().prefetch(buffer_size=AUTOTUNE)
#     validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)
#     test_dataset = test_dataset.cache().prefetch(buffer_size=AUTOTUNE)
    
#     print("Datasets loaded and optimized.")
#     return train_dataset, validation_dataset, test_dataset, class_names

# def build_model():
#     """Build and compile the CNN model."""
#     print("Building model architecture...")
    
#     model = keras.Sequential([
#         # Input layer: 48x48 image, 1 channel (grayscale)
#         layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 1)),
        
#         # Normalize pixel values from [0, 255] to [0, 1]
#         layers.Rescaling(1./255),
        
#         # --- CNN Block 1 ---
#         layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
#         layers.MaxPooling2D(),
        
#         # --- CNN Block 2 ---
#         layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
#         layers.MaxPooling2D(),
        
#         # --- CNN Block 3 ---
#         layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
#         layers.MaxPooling2D(),
        
#         # --- Classifier Head ---
#         layers.Flatten(),  # Flatten the 3D features into a 1D vector
#         layers.Dense(128, activation='relu'),
#         layers.Dropout(0.5), # Add dropout to reduce overfitting
        
#         # Output layer: 7 neurons (one for each class), softmax for probabilities
#         layers.Dense(NUM_CLASSES, activation='softmax')
#     ])
    
#     # Compile the model
#     model.compile(
#         optimizer='adam',
#         loss='sparse_categorical_crossentropy', # Use 'sparse' because labels are integers
#         metrics=['accuracy']
#     )
    
#     print("Model built and compiled.")
#     model.summary() # Print a summary of the model
#     return model

# def train_and_evaluate(model, train_ds, val_ds, test_ds):
#     """Train the model, plot history, and evaluate."""
#     print(f"--- Starting Model Training for {EPOCHS} epochs ---")
    
#     history = model.fit(
#         train_ds,
#         validation_data=val_ds,
#         epochs=EPOCHS
#     )
    
#     print("--- Training Complete ---")
    
#     # --- Evaluate on Test Data ---
#     print("Evaluating model on test data (unseen)...")
#     test_loss, test_acc = model.evaluate(test_ds)
#     print(f"\nTest Accuracy: {test_acc * 100:.2f}%")
    
#     # --- Save the Model ---
#     print(f"Saving model to {MODEL_SAVE_PATH}...")
#     model.save(MODEL_SAVE_PATH)
#     print("Model saved successfully!")
    
#     return history

# if __name__ == '__main__':
#     # Make sure we're in the right directory
#     # This script assumes 'data' is a subdirectory
#     # and we're running from the 'backend' folder.
#     import os
    
#     # Load the data
#     train_ds, val_ds, test_ds, class_names = load_data()
    
#     # Build the model
#     model = build_model()
    
#     # Train, evaluate, and save
#     train_and_evaluate(model, train_ds, val_ds, test_ds)
    
#     print("--- All Done ---")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import os # Import os for the path joining

# --- Configuration ---
DATA_DIR = 'data'
IMG_HEIGHT = 48
IMG_WIDTH = 48
BATCH_SIZE = 32
NUM_CLASSES = 7  # angry, disgust, fear, happy, sad, surprise, neutral
EPOCHS = 50      # INCREASED: 20 is too few. 50 is a good start.
MODEL_SAVE_PATH = 'mindscan_emotion_model_v2.h5' # Save as a new file
# --- End Configuration ---

def load_data():
    """Load train, validation, and test datasets from the 'data' directory."""
    print("Loading datasets...")
    
    # Create the training dataset
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'train'),
        validation_split=None,
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode='grayscale'
    )
    
    # Create the validation dataset
    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'validation'),
        validation_split=None,
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode='grayscale'
    )
    
    # Create the test dataset
    test_dataset = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'test'),
        validation_split=None,
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode='grayscale'
    )
    
    class_names = train_dataset.class_names
    print(f"Classes found: {class_names}")
    
    AUTOTUNE = tf.data.AUTOTUNE
    train_dataset = train_dataset.cache().prefetch(buffer_size=AUTOTUNE)
    validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)
    test_dataset = test_dataset.cache().prefetch(buffer_size=AUTOTUNE)
    
    print("Datasets loaded and optimized.")
    return train_dataset, validation_dataset, test_dataset, class_names

def build_model():
    """
    Build and compile an IMPROVED CNN model with Data Augmentation
    and Batch Normalization.
    """
    print("Building improved model architecture...")

    # --- 1. Data Augmentation Layer ---
    # This will "wiggle" the training images to create more variety
    data_augmentation = keras.Sequential(
      [
        layers.RandomFlip("horizontal", input_shape=(IMG_HEIGHT, IMG_WIDTH, 1)),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
      ]
    )
    
    model = keras.Sequential([
        # Add the augmentation layers first
        data_augmentation,
        
        # Normalize pixel values from [0, 255] to [0, 1]
        layers.Rescaling(1./255),
        
        # --- CNN Block 1 ---
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(), # ADDED
        layers.Activation('relu'),   # ADDED (activation comes after BN)
        layers.MaxPooling2D(),
        
        # --- CNN Block 2 ---
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(), # ADDED
        layers.Activation('relu'),   # ADDED
        layers.MaxPooling2D(),
        
        # --- CNN Block 3 ---
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(), # ADDED
        layers.Activation('relu'),   # ADDED
        layers.MaxPooling2D(),
        
        # --- Classifier Head ---
        layers.Flatten(),
        layers.Dense(128),
        layers.BatchNormalization(), # ADDED
        layers.Activation('relu'),   # ADDED
        layers.Dropout(0.5), # Keep Dropout to prevent overfitting
        
        # Output layer
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    # Compile the model
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Model built and compiled.")
    model.summary()
    return model

def train_and_evaluate(model, train_ds, val_ds, test_ds):
    """Train the model, plot history, and evaluate."""
    print(f"--- Starting Model Training for {EPOCHS} epochs ---")
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS
    )
    
    print("--- Training Complete ---")
    
    print("Evaluating model on test data (unseen)...")
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"\nTest Accuracy: {test_acc * 100:.2f}%")
    
    print(f"Saving model to {MODEL_SAVE_PATH}...")
    model.save(MODEL_SAVE_PATH)
    print("Model saved successfully!")
    
    return history

if __name__ == '__main__':
    train_ds, val_ds, test_ds, class_names = load_data()
    model = build_model()
    train_and_evaluate(model, train_ds, val_ds, test_ds)
    print("--- All Done ---")