import pickle
from img2vec_pytorch import Img2Vec
from PIL import Image

# Load the trained model from pickle file
with open('./model.p', 'rb') as f:
    model = pickle.load(f)

# Initialize Img2Vec for feature extraction
img2vec = Img2Vec()

# Path to the image you want to classify
image_path = 'data/test/cloudy/cloudy4.jpg'

# Open the image (default mode may vary, so ensure it's compatible)
img = Image.open(image_path).convert('RGB')

# Extract feature vector from the image using Img2Vec
features = img2vec.get_vec(img)

# Predict the class label using the trained model
pred = model.predict([features])

# Print predicted label
print(f"Predicted class: {pred[0]}")
