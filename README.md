# Crop-disease-detection.

## AIM:

To detect crop leaf diseases automatically using image processing and deep learning, so that farmers can identify the disease early and take proper treatment to protect crops.

## PROBLEM STATEMENT:

Farmers usually identify crop diseases by seeing leaf color and spots.
This method is slow, needs expert knowledge, and mistakes can happen.
Because of this, crops get damaged and farmers face loss.

So, there is a need for a system that can analyze leaf images and detect the disease accurately using machine learning.

## ALGORITHM:

Collect crop leaf images (healthy and diseased).

Resize and normalize the images.

Split dataset into training and testing data.

Train a CNN (Convolutional Neural Network) model.

Extract features from leaf images.

Classify the image into healthy or disease type.

Predict the disease for a new input leaf image.

Display the disease name and confidence.

## PROGRAM:

```
import random
random.seed(0)
import numpy as np
np.random.seed(0)
import tensorflow as tf
tf.random.set_seed(0)

import os
import json
from zipfile import ZipFile
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers,models

!pip install kaggle

kaggle_credentails=json.load(open("kaggle (1).json"))
os.environ['KAGGLE_USERNAME']=kaggle_credentails["username"]
os.environ['KAGGLE_KEY']=kaggle_credentails["key"]

!kaggle datasets download -d abdallahalidev/plantvillage-dataset

with ZipFile("plantvillage-dataset.zip",'r') as zip_ref:
  zip_ref.extractall()

print(os.listdir("plantvillage dataset"))
print(len(os.listdir("plantvillage dataset/segmented")))
print(os.listdir("plantvillage dataset/segmented")[:5])

print(len(os.listdir("plantvillage dataset/color")))
print(os.listdir("plantvillage dataset/color")[:5])

print(len(os.listdir("plantvillage dataset/grayscale")))
print(os.listdir("plantvillage dataset/grayscale")[:5])

print(len(os.listdir("plantvillage dataset/color/Grape___healthy")))
print(os.listdir("plantvillage dataset/color/Grape___healthy")[:5])

base_dir='plantvillage dataset/color'

image_path='/content/plantvillage dataset/color/Apple__Cedar_apple_rust/025b2b9a-0ec4-4132-96ac-7f2832d0db4a__FREC_C.Rust 3655.JPG'
img=mpimg.imread(image_path)
print(img.shape)
plt.imshow(img)
plt.axis('off')
plt.show()
img_size=96
batch_size=32

import os
import shutil
import random

base_dir = '/content/plantvillage dataset/color'
subset_dir = '/content/plantvillage_subset'

os.makedirs(subset_dir, exist_ok=True)

classes = [
    'Apple___Black_rot',
    'Tomato___Early_blight',
    'Orange__Haunglongbing(Citrus_greening)'
]

num_images = 20  # small number for fast training

for cls in classes:
    src_folder = os.path.join(base_dir, cls)
    dst_folder = os.path.join(subset_dir, cls)
    os.makedirs(dst_folder, exist_ok=True)

    images = os.listdir(src_folder)
    selected_images = random.sample(images, min(len(images), num_images))

    for img_name in selected_images:
        shutil.copy(
            os.path.join(src_folder, img_name),
            os.path.join(dst_folder, img_name)
        )

print("✅ Subset created successfully!")

from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    '/content/plantvillage_subset',
    target_size=(96,96),
    batch_size=8,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    '/content/plantvillage_subset',
    target_size=(96,96),
    batch_size=8,
    class_mode='categorical',
    subset='validation'
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input

num_classes = train_data.num_classes

model = Sequential([
    Input(shape=(96,96,3)),
    
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.5),
    
    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=3
)
import matplotlib.pyplot as plt

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()
disease_solutions = {
    "Apple___Black_rot": 
    "Remove infected leaves and fruits. Use copper-based fungicide. Avoid excess moisture.",

    "Apple___Apple_scab": 
    "Prune affected branches. Apply fungicide early in season. Keep field clean.",

    "Apple___Cedar_apple_rust": 
    "Remove nearby cedar trees if possible. Use appropriate fungicide spray.",

    "Orange__Haunglongbing(Citrus_greening)": 
    "Remove infected trees completely. Control insects like psyllids. Use disease-free seedlings.",

    "Tomato___Early_blight": 
    "Remove infected leaves. Use mulch. Apply fungicide. Avoid overhead watering.",

    "Tomato___Late_blight": 
    "Destroy infected plants. Use resistant varieties. Spray fungicide regularly.",

    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": 
    "Control whiteflies. Remove infected plants. Use virus-free seeds.",

    "Potato___Early_blight": 
    "Remove infected leaves. Practice crop rotation. Use fungicide spray.",

    "Potato___Late_blight": 
    "Destroy infected plants. Avoid wet conditions. Apply fungicide.",

    "Pepper,bell__Bacterial_spot": 
    "Remove infected plants. Use copper sprays. Avoid water splash.",

    "Grape___Black_rot": 
    "Prune infected vines. Apply fungicide. Ensure proper air circulation.",

    "Healthy": 
    "Plant is healthy. Continue proper watering and regular monitoring."
}
solution = disease_solutions.get(
    predicted_disease,
    "Consult agricultural expert for proper treatment."
)

print("Predicted Disease:", predicted_disease)
print("Recommended Precautions:")
print(solution)
plt.imshow(img)
plt.axis('off')
plt.title(f"Disease: {predicted_disease}")
plt.show()

print("🌱 Farmer Precautions:")
print(solution)

```

## OUTPUT:
### MODEL LOSS:

<img width="627" height="423" alt="Screenshot 2025-12-25 224355" src="https://github.com/user-attachments/assets/a425d875-8f66-4f0b-8a55-2fef1c2a4122" />

### MODEL ACCURACY:
<img width="668" height="432" alt="Screenshot 2025-12-25 224409" src="https://github.com/user-attachments/assets/946f08a4-2404-4b04-9ec5-371975c086e3" />

### DETECTION:
<img width="645" height="441" alt="Screenshot 2025-12-25 224444" src="https://github.com/user-attachments/assets/6b70ad24-2202-4faf-9790-b65bd7d5dc47" />

## RESULT:

The crop disease detection system successfully identifies diseases from leaf images with good accuracy.
The model correctly classifies different crop diseases and healthy leaves.
This system helps farmers to detect diseases early, reduce crop loss, and increase productivity.



