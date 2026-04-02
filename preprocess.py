import os
import cv2
import pandas as pd
import numpy as np
from tqdm import tqdm

# --- Configuration ---
INPUT_CSV_PATH = 'archive/fer2013.csv'
OUTPUT_BASE_PATH = 'data'
# These labels MUST match the order of the FER-2013 dataset
LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
# --- End Configuration ---

def create_dirs():
    """Create the directory structure."""
    print(f"Creating directory structure at '{OUTPUT_BASE_PATH}'...")
    # Loop through each "Usage" type
    for usage in ['train', 'validation', 'test']:
        usage_path = os.path.join(OUTPUT_BASE_PATH, usage)
        os.makedirs(usage_path, exist_ok=True)
        
        # Loop through each "Emotion" label
        for label in LABELS:
            label_path = os.path.join(usage_path, label)
            os.makedirs(label_path, exist_ok=True)
    print("Directory structure created successfully.")

def preprocess_data():
    """Read the CSV, convert pixel strings to images, and save them."""
    
    # Check if CSV exists
    if not os.path.exists(INPUT_CSV_PATH):
        print(f"--- ERROR ---")
        print(f"Cannot find input file at '{INPUT_CSV_PATH}'")
        print("Please make sure your 'fer2013.csv' file is inside an 'archive' folder.")
        print("--- END ERROR ---")
        return

    print(f"Loading data from {INPUT_CSV_PATH}...")
    data = pd.read_csv(INPUT_CSV_PATH)
    
    print("Processing data and saving images... (This may take a few minutes)")
    
    # Use tqdm for a progress bar by wrapping the DataFrame iterator
    for index, row in tqdm(data.iterrows(), total=data.shape[0]):
        try:
            # 1. Get the data from the row
            pixels_str = row['pixels']
            emotion_idx = row['emotion']
            usage = row['Usage']
            
            # 2. Determine the correct output folder (train/validation/test)
            if usage == 'Training':
                folder = 'train'
            elif usage == 'PublicTest':
                folder = 'validation'
            else: # 'PrivateTest'
                folder = 'test'
            
            # 3. Get the correct emotion label from the index
            label = LABELS[emotion_idx]
            
            # 4. Convert the pixel string to a 48x48 image array
            # We use 'uint8' as the pixels are 0-255
            pixels = np.array(pixels_str.split(' '), dtype='uint8')
            image = pixels.reshape(48, 48)
            
            # 5. Define the final image path and name
            img_name = f'img_{index}.png'
            img_path = os.path.join(OUTPUT_BASE_PATH, folder, label, img_name)
            
            # 6. Save the image using OpenCV
            cv2.imwrite(img_path, image)
            
        except Exception as e:
            print(f"Error processing row {index}: {e}")

    print("--- Preprocessing Complete! ---")
    print(f"Image data saved to the '{OUTPUT_BASE_PATH}' directory.")

# Standard Python entry point
if __name__ == '__main__':
    create_dirs()
    preprocess_data()