import cv2
import os

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

def process_image_with_mask(image_path, mask_path=None):
    """Read an image and its corresponding mask (optional), apply the mask, and return the masked image."""
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if mask_path:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        # Ensure dimensions match
        if image.shape != mask.shape:
            mask = cv2.resize(mask, image.shape, interpolation=cv2.INTER_NEAREST) # Resize mask to match image dimensions
        image = cv2.bitwise_and(image, image, mask=mask) # apply the mask
    return image

def preprocess_images(df):
    """Preprocess images in a DataFrame by reading them, applying masks if provided, and saving the results."""
    print(f"Preprocessing {len(df)} images...")
    for i, row in df.iterrows():
        image = process_image_with_mask(row['image_path'], row['mask_path'])
        new_path = row['image_path'].replace("raw", "processed")
        os.makedirs(os.path.dirname(new_path), exist_ok=True)
        cv2.imwrite(new_path, image)
        df.loc[i, 'processed_image_path'] = new_path  # Add path of processed image
    print(f"Preprocessing complete. Processed images saved at 'data/processed/'.")
    return df

def split_dataset(df, test_size=0.2, random_state=42):
    """Split the dataset into training and testing sets."""
    print("Splitting dataset into train and test sets...")
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df['label'])
    print("Dataset splitting complete.")
    print(f"Train set size: {len(train_df)}, Test set size: {len(test_df)}")
    print("Class distribution in Train set:")
    print(train_df['label'].value_counts())
    print("Class distribution in Test set:")
    print(test_df['label'].value_counts())
    return train_df, test_df

if __name__ == "__main__":
    df = pd.read_csv("data/raw/metadata.csv") # open raw metadata
    df = preprocess_images(df) # preprocess images and update dataframe
    df.to_csv("data/processed/metadata_processed.csv", index=False) # save updated dataframe

    # Split dataset into train and test sets
    print("Splitting dataset into train and test sets...")
    train_df, test_df = split_dataset(df)
    train_df.to_csv("data/processed/train_metadata.csv", index=False)
    test_df.to_csv("data/processed/test_metadata.csv", index=False)
    print("Train and test metadata saved at 'data/processed/'.")
