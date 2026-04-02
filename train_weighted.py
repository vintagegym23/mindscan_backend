import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16
import os
import numpy as np
# --- NEW IMPORT ---
from sklearn.utils import class_weight 

# --- Configuration ---
DATA_DIR = 'data'
IMG_HEIGHT = 48
IMG_WIDTH = 48
BATCH_SIZE = 32
NUM_CLASSES = 7
INITIAL_EPOCHS = 20
FINETUNE_EPOCHS = 10 
MODEL_SAVE_PATH = 'mindscan_weighted_model.h5' # New name
# --- End Configuration ---

def load_data_rgb():
    """Load train, validation, and test datasets in RGB color mode."""
    print("Loading datasets in RGB...")
    
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'train'),
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode='rgb'
    )
    
    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'validation'),
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode='rgb'
    )
    
    test_dataset = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'test'),
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode='rgb'
    )
    
    class_names = train_dataset.class_names
    print(f"Classes found: {class_names}")
    
    # --- NEW: We need to get the labels to calculate weights ---
    print("Calculating class weights...")
    train_labels = np.concatenate([y for x, y in train_dataset], axis=0)
    class_weights_array = class_weight.compute_class_weight(
        'balanced',
        classes=np.unique(train_labels),
        y=train_labels
    )
    class_weight_dict = dict(enumerate(class_weights_array))
    print("Class weights calculated:")
    print(class_weight_dict)
    # --- END NEW ---
    
    AUTOTUNE = tf.data.AUTOTUNE
    train_dataset = train_dataset.cache().prefetch(buffer_size=AUTOTUNE)
    validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)
    test_dataset = test_dataset.cache().prefetch(buffer_size=AUTOTUNE)
    
    print("Datasets loaded and optimized.")
    # --- MODIFIED: Return the weights ---
    return train_dataset, validation_dataset, test_dataset, class_names, class_weight_dict

def build_model():
    """Build a model using VGG16, ready for fine-tuning."""
    print("Building transfer learning model...")

    base_model = VGG16(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        include_top=False,
        weights='imagenet'
    )
    
    base_model.trainable = False
    
    model = keras.Sequential([
        base_model,
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model, base_model

def main():
    # --- MODIFIED: Get the weights dict ---
    train_ds, val_ds, test_ds, class_names, class_weight_dict = load_data_rgb()
    model, base_model = build_model()
    
    # --- STAGE 1: Train the Head ---
    print("\n--- STAGE 1: Training Classifier Head ---")
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS,
        class_weight=class_weight_dict # --- NEW: Pass the weights ---
    )
    
    # --- STAGE 2: Fine-Tuning ---
    print("\n--- STAGE 2: Fine-Tuning ---")
    
    base_model.trainable = True
    
    for layer in base_model.layers[:-4]:
        layer.trainable = False
        
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5), # 0.00001
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Model re-compiled for fine-tuning. Training last 4 base layers + head.")
    
    history_fine = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS + FINETUNE_EPOCHS,
        initial_epoch=history.epoch[-1],
        class_weight=class_weight_dict # --- NEW: Pass the weights again ---
    )
    
    # --- Evaluation ---
    print("--- Evaluating Final Model ---")
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"\nFinal Test Accuracy: {test_acc * 100:.2f}%")
    
    print(f"Saving model to {MODEL_SAVE_PATH}...")
    model.save(MODEL_SAVE_PATH)
    print("Model saved successfully!")

if __name__ == '__main__':
    main()