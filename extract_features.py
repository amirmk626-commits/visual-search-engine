import os
import pickle
import numpy as np
import cv2
import torch
import torchvision.transforms as transforms
from torchvision.models import resnet50, ResNet50_Weights
import faiss

DATA_FOLDER = "data"
INDEX_FOLDER = "index"
FEATURES_FILE = os.path.join(INDEX_FOLDER, "features.npy")
METADATA_FILE = os.path.join(INDEX_FOLDER, "metadata.pkl")
INDEX_FILE = os.path.join(INDEX_FOLDER, "faiss_index.bin")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def extract_features(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model(image).squeeze().cpu().numpy()
    return features

image_paths = []
for file_name in os.listdir(DATA_FOLDER):
    if file_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        image_paths.append(os.path.join(DATA_FOLDER, file_name))

print(f"Found {len(image_paths)} images.")
if not image_paths:
    raise ValueError("No images found in data folder!")

features_list = []
for path in image_paths:
    print(f"Processing: {path}")
    features = extract_features(path)
    features_list.append(features)

features_array = np.array(features_list).astype('float32')
with open(METADATA_FILE, "wb") as f:
    pickle.dump({"paths": image_paths}, f)

dimension = features_array.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(features_array)

faiss.write_index(index, INDEX_FILE)
np.save(FEATURES_FILE, features_array)

print(f"Done! Extracted features for {len(image_paths)} images.")
print(f"Features saved to: {FEATURES_FILE}")
print(f"Metadata saved to: {METADATA_FILE}")
print(f"FAISS index saved to: {INDEX_FILE}")