# import streamlit as st 
# import numpy as np
# import cv2 
# import torch 
# import shap 
# import tensorflow as tf 
# from tensorflow.keras.models import load_model 
# import matplotlib.pyplot as plt 
# from torchvision import transforms 
# from torchvision.transforms.functional import to_pil_image 

# # Load models
# @st.cache_resource

# # def load_models():
# #     classifier = load_model("model/my_vgg16_model.h5")
# #     segmenter = torch.load("model/unet_brain_tumor_seg_model1.pth", map_location=torch.device("cpu"))
# #     segmenter.eval()
# #     return classifier, segmenter

# # classifier, segmenter = load_models()

# # # Class map
# # CLASS_MAP = {
# #     0: "Meningioma",
# #     1: "Glioma",
# #     2: "Pituitary"
# # }

# # # Preprocess image for classifier
# # def preprocess_image_for_classification(image):
# #     image = image.resize((224, 224))
# #     img_array = np.array(image) / 255.0
# #     img_array = np.expand_dims(img_array, axis=0)
# #     return img_array

# # # Preprocess image for segmentation
# # def preprocess_image_for_segmentation(image):
# #     transform = transforms.Compose([
# #         transforms.Resize((256, 256)),
# #         transforms.ToTensor()
# #     ])
# #     return transform(image).unsqueeze(0)

# # # Predict class
# # def classify_image(image_array):
# #     predictions = classifier.predict(image_array)
# #     class_index = np.argmax(predictions)
# #     return CLASS_MAP[class_index], predictions

# # # Segment tumor
# # @torch.no_grad()
# # def segment_image(image_tensor):
# #     output = segmenter(image_tensor)
# #     output = torch.sigmoid(output)
# #     mask = (output > 0.5).float()
# #     return mask.squeeze().numpy()

# # # SHAP explanation
# # def generate_shap(image_array):
# #     background = image_array.copy()
# #     e = shap.GradientExplainer(classifier, background)
# #     shap_values = e.shap_values(image_array)
# #     return shap_values

# # # Streamlit app
# # st.set_page_config(page_title="Brain Tumor Classification & Segmentation", layout="centered")
# # st.title("🧠 Brain Tumor Detection App")

# # uploaded_file = st.file_uploader("Upload a brain MRI scan (PNG/JPG)", type=["png", "jpg", "jpeg"])

# # if uploaded_file is not None:
# #     image = Image.open(uploaded_file).convert("RGB")
# #     st.image(image, caption="Uploaded MRI", use_column_width=True)

# #     # Classification
# #     st.subheader("🔍 Classification")
# #     img_array = preprocess_image_for_classification(image)
# #     predicted_label, probs = classify_image(img_array)
# #     st.success(f"Predicted Tumor Type: {predicted_label}")

# #     # SHAP
# #     st.subheader("🧠 SHAP Explanation")
# #     shap_values = generate_shap(img_array)
# #     st.set_option('deprecation.showPyplotGlobalUse', False)
# #     shap.image_plot(shap_values, -img_array)
# #     st.pyplot(bbox_inches='tight')

# #     # Segmentation
# #     st.subheader("🩻 Tumor Segmentation")
# #     img_tensor = preprocess_image_for_segmentation(image)
# #     mask = segment_image(img_tensor)
# #     mask_img = to_pil_image(torch.tensor(mask))
# #     st.image(mask_img, caption="Tumor Segmentation

# # app.py
# import streamlit as st
# import numpy as np
# import cv2
# import shap
# import tensorflow as tf
# from tensorflow.keras.models import load_model
# from PIL import Image
# import matplotlib.pyplot as plt

# # Load the model
# model = load_model("my_vgg16_model.h5")

# # Class names (update based on your labels)
# class_names = ["Glioma", "Meningioma", "Pituitary"]

# # Preprocess uploaded image
# def preprocess_image(uploaded_file):
#     img = Image.open(uploaded_file).convert("L")  # grayscale
#     img = np.array(img)
#     img = np.where(img > 10, img, 0)  # Skull stripping
#     img = (img - np.min(img)) / (np.max(img) - np.min(img))  # Normalize
#     img = cv2.resize(img, (224, 224))
#     img = np.stack((img,) * 3, axis=-1)  # 3 channels for VGG
#     return np.expand_dims(img, axis=0)

# # SHAP explainer
# @st.cache_resource
# def load_explainer():
#     background = np.random.rand(1, 224, 224, 3)
#     return shap.DeepExplainer(model, background)

# explainer = load_explainer()

# # Streamlit UI
# st.title("🧠 Brain Tumor Type Detection")
# uploaded_file = st.file_uploader("Upload Brain Scan Image", type=["png", "jpg", "jpeg"])

# if uploaded_file:
#     st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
    
#     # Preprocess and predict
#     img_input = preprocess_image(uploaded_file)
#     pred = model.predict(img_input)
#     pred_class = class_names[np.argmax(pred)]

#     st.success(f"### 🩺 Prediction: {pred_class} (Confidence: {np.max(pred):.2f})")

#     # SHAP output
#     st.subheader("🔍 Model Explanation using SHAP")
#     shap_values = explainer.shap_values(img_input)
    
#     plt.figure(figsize=(6, 6))
#     shap.image_plot(shap_values, img_input, show=False)
#     st.pyplot(plt)

import streamlit as st
import numpy as np
import cv2
import shap
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import matplotlib.pyplot as plt
import torch

st.set_page_config(page_title="Brain Tumor Classifier", layout="centered")

# Load model once and cache
@st.cache_resource
def load_trained_model():
    return load_model("my_vgg16_model.h5")

model = load_trained_model()

# Class labels - update if needed
class_names = ["Glioma", "Meningioma", "Pituitary"]

# Preprocess uploaded image
def preprocess_image(uploaded_file):
    img = Image.open(uploaded_file).convert("L")  # grayscale
    img = np.array(img)
    img = np.where(img > 10, img, 0)  # Skull stripping
    img = (img - np.min(img)) / (np.max(img) - np.min(img))  # Normalize
    img = cv2.resize(img, (224, 224))
    img = np.stack((img,) * 3, axis=-1)  # for VGG16 input
    return np.expand_dims(img, axis=0)

# SHAP Explainer (once per session)
@st.cache_resource
def load_explainer():
    background = np.random.rand(1, 224, 224, 3)
    return shap.DeepExplainer(model, background)

explainer = load_explainer()

# UI
st.title("Brain Tumor Type Detection ")

uploaded_file = st.file_uploader("📤 Upload a Brain Scan Image", type=["png", "jpg", "jpeg"])

if uploaded_file:
    st.image(uploaded_file, caption="🖼️ Uploaded Image", use_container_width=True)

    # Preprocess
    img_input = preprocess_image(uploaded_file)

    # Prediction
    pred = model.predict(img_input)[0]
    pred_class = class_names[np.argmax(pred)]
    confidence = np.max(pred)

    st.success(f"### 🧪 Prediction: `{pred_class}` (Confidence: `{confidence*100:.2f}%`)")

 