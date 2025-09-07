import os
import pickle

from img2vec_pytorch import Img2Vec
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Initialize Img2Vec (extracts feature vectors from images using pretrained models like ResNet)
img2vec = Img2Vec()

# Define dataset directories
data_dir = './data'
train_dir = os.path.join(data_dir, 'train')  # training dataset path
test_dir = os.path.join(data_dir, 'test')    # testing dataset path

# Dictionary to store features and labels for training/testing
data = {}

# Loop through training and testing directories
for j, dir_ in enumerate([train_dir, test_dir]):
    features = []  # to hold extracted feature vectors
    labels = []    # to hold corresponding labels (categories)

    # Each subfolder inside dir_ represents a category (e.g., 'empty', 'not_empty')
    for category in os.listdir(dir_):
        category_path = os.path.join(dir_, category)

        # Loop through images in this category
        for img_path in os.listdir(category_path):
            img_path_ = os.path.join(category_path, img_path)

            # Load image and ensure it is in RGB mode
            img = Image.open(img_path_).convert('RGB')

            # Extract feature vector using Img2Vec
            img_features = img2vec.get_vec(img)

            # Store feature vector and label
            features.append(img_features)
            labels.append(category)

    # Save extracted features and labels into dictionary
    data[['training_data', 'testing_data'][j]] = features
    data[['training_labels', 'testing_labels'][j]] = labels

# Print dictionary keys to confirm structure
print(data.keys())

# Initialize Random Forest classifier
model = RandomForestClassifier()

# Train classifier on extracted training features
model.fit(data['training_data'], data['training_labels'])

# Predict labels for test dataset
y_pred = model.predict(data['testing_data'])

# Evaluate classification accuracy
score = accuracy_score(y_pred, data['testing_labels'])
print(f'{score * 100:.2f}% of test samples were correctly classified')

# Save trained model to a pickle file
with open('./model.p', 'wb') as f:
    pickle.dump(model, f)
