import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16
import os

# --- Configuration ---
DATA_DIR = 'data'
IMG_HEIGHT = 48
IMG_WIDTH = 48
BATCH_SIZE = 32
NUM_CLASSES = 7
EPOCHS = 20 # Transfer learning is faster, 20 epochs is a good start
MODEL_SAVE_PATH = 'mindscan_transfer_model.h5'
# --- End Configuration ---

def load_data_rgb(): # Renamed function
    """Load train, validation, and test datasets in RGB color mode."""
    print("Loading datasets in RGB...")
    
    # Create the training dataset
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'train'),
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode='rgb' # VGG16 requires 3 color channels
    )
    
    # Create the validation dataset
    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'validation'),
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode='rgb'
    )
    
    # Create the test dataset
    test_dataset = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'test'),
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode='rgb'
    )
    
    class_names = train_dataset.class_names
    print(f"Classes found: {class_names}")
    
    AUTOTUNE = tf.data.AUTOTUNE
    train_dataset = train_dataset.cache().prefetch(buffer_size=AUTOTUNE)
    validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)
    test_dataset = test_dataset.cache().prefetch(buffer_size=AUTOTUNE)
    
    print("Datasets loaded and optimized.")
    return train_dataset, validation_dataset, test_dataset, class_names

def build_transfer_model():
    """Build a model using VGG16 for transfer learning."""
    print("Building transfer learning model...")

    # Load the VGG16 model, pre-trained on ImageNet
    # include_top=False means we don't load the final classifier layer
    base_model = VGG16(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze the base model so we don't re-train it
    base_model.trainable = False
    
    # Create our new model "head"
    model = keras.Sequential([
        base_model, # The frozen VGG16 base
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation='softmax') # Our output layer
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Model built and compiled.")
    base_model.summary()
    model.summary()
    return model

def train_and_evaluate(model, train_ds, val_ds, test_ds):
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
    train_ds, val_ds, test_ds, class_names = load_data_rgb()
    model = build_transfer_model()
    train_and_evaluate(model, train_ds, val_ds, test_ds)
    print("--- All Done ---")