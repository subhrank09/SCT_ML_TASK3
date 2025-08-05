import os
import numpy as np
from skimage.io import imread
from skimage.transform import resize
from skimage.feature import hog
from tqdm import tqdm

def extract_hog_features(image_path, size=(128, 128)):
    image = imread(image_path, as_gray=True)
    image = resize(image, size)
    features = hog(image, pixels_per_cell=(8,8), cells_per_block=(2,2))
    return features

def process_folder(image_folder, label, size=(128, 128), max_images=500):
    features, labels = [], []
    count = 0
    for filename in tqdm(os.listdir(image_folder)):
        if filename.lower().endswith((".jpg", ".png", ".jpeg")):
            if count >= max_images:
                break
            try:
                f = extract_hog_features(os.path.join(image_folder, filename), size=size)
                features.append(f)
                labels.append(label)
                count += 1
            except Exception as e:
                print(f"Skipping {filename}: {e}")
    return features, labels

def main():
    cat_dir = 'data/train/cat'  # Correct folder for cats
    dog_dir = 'data/train/dog'  # Correct folder for dogs

    cat_features, cat_labels = process_folder(cat_dir, 0, max_images=500)
    dog_features, dog_labels = process_folder(dog_dir, 1, max_images=500)

    X = np.vstack([cat_features, dog_features])
    y = np.hstack([cat_labels, dog_labels])

    np.save('features.npy', X)
    np.save('labels.npy', y)

if __name__ == "__main__":
    main()
