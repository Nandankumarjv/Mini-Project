# 🌿 PythoCureNet:A Plant Disease Identifier using Cnn

A web-based Plant Disease Detection System built using **Python, Flask, TensorFlow, MobileNetV2, HTML, CSS, and JavaScript**.

The application allows users to upload a plant leaf image, detects the disease using a trained deep learning model, and provides the corresponding remedy in multiple languages.

---

# 🚀 Features

- 🌱 Detects plant leaf diseases using Deep Learning
- 📷 Upload leaf images from your computer
- 🤖 MobileNetV2 Transfer Learning Model
- 💊 Displays disease remedies
- 🌍 Multi-language support
  - English
  - Hindi
  - Telugu
  - Tamil
  - Kannada
  - Bengali
- 🍃 Detects whether the uploaded image is a Healthy or Diseased leaf
- 📈 Displays prediction confidence
- 🎨 Modern Responsive User Interface

---

# 🛠 Technologies Used

## Frontend

- HTML5
- CSS3
- JavaScript

## Backend

- Python
- Flask

## Deep Learning

- TensorFlow
- Keras
- MobileNetV2

## Image Processing

- OpenCV
- Pillow
- NumPy

---

# 📂 Project Structure

```
PlantVillage2/

│── app.py
│── train_model.py
│── requirements.txt
│── class_names.json
│── README.md

│
├── templates/
│     └── index.html
│
├── static/
│     ├── css/
│     │      style.css
│     ├── js/
│     │      script.js
│     └── uploads/
│
├── PlantVillage_dataset/
│
└── plant_disease_model.h5
```

---

# 📊 Dataset

Dataset Used:

PlantVillage Dataset

The dataset contains healthy and diseased plant leaf images including:

- Tomato
- Potato
- Pepper

Diseases include:

- Healthy
- Early Blight
- Late Blight
- Septoria Leaf Spot
- Leaf Mold
- Bacterial Spot
- Target Spot
- Spider Mites
- Yellow Leaf Curl Virus
- Mosaic Virus

---

# ⚙ Installation

## Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/PlantVillage2.git
```

```bash
cd PlantVillage2
```

---

## Create Virtual Environment

Windows

```bash
python -m venv venv
```

Activate

```bash
venv\Scripts\activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🧠 Train the Model

Run

```bash
python train_model.py
```

After training, the following files will be created:

```
plant_disease_model.h5

class_names.json

best_model.h5
```

---

# ▶ Run the Application

```bash
python app.py
```

Open your browser and visit

```
http://127.0.0.1:5000
```

---

# 📷 How to Use

1. Open the application.
2. Upload a plant leaf image.
3. Select your preferred language.
4. Click **Predict Disease**.
5. View:
   - Disease Name
   - Prediction Confidence
   - Recommended Remedy

---

# 📈 Model

Transfer Learning Model:

**MobileNetV2**

Training Features:

- Data Augmentation
- Early Stopping
- Model Checkpoint
- Image Normalization
- Transfer Learning

---

# 📦 Required Libraries

- Flask
- TensorFlow
- NumPy
- Pillow
- OpenCV
- Translate
- Deep Translator
- Matplotlib
- Scikit-Learn
- h5py
