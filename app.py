import streamlit as st
import pickle
import faiss
import numpy as np
import cv2
import torch
import torchvision.transforms as transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
import os

st.set_page_config(page_title="Visual Search Engine", layout="wide")
st.title("🔍 Visual Search Engine")
st.write("Upload an image to find the most similar images in the database.")

@st.cache_resource
def load_assets():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    model = model.to(device)
    model.eval()
    
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    index = faiss.read_index("index/faiss_index.bin")
    with open("index/metadata.pkl", "rb") as f:
        metadata = pickle.load(f)
    
    return model, transform, device, index, metadata

model, transform, device, index, metadata = load_assets()

def extract_features(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model(image).squeeze().cpu().numpy()
    return features

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, channels="BGR", caption="Uploaded Image", use_container_width=True)
    
    if st.button("Search Similar Images"):
        with st.spinner("Searching..."):
            query_features = extract_features(image).astype('float32').reshape(1, -1)
            k = 3
            distances, indices = index.search(query_features, k)
            
            st.subheader(f"✅ {len(indices[0])} most similar images found:")
            cols = st.columns(k)
            
            for i, (idx, col) in enumerate(zip(indices[0], cols)):
                if idx != -1:
                    image_path = metadata['paths'][idx]
                    similar_image = cv2.imread(image_path)
                    distance = distances[0][i]
                    
                    with col:
                        st.image(similar_image, channels="BGR", caption=f"Match {i+1}\nDistance: {distance:.3f}", use_container_width=True)
                        st.write(f"📁 {os.path.basename(image_path)}")