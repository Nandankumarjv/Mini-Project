from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from translate import Translator
import os
import json
from PIL import Image
import cv2

# -----------------------------
# Flask Configuration
# -----------------------------
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"

# -----------------------------
# Load Model
# -----------------------------
model = tf.keras.models.load_model("plant_disease_model.h5")

# -----------------------------
# Load Class Names
# -----------------------------
with open("class_names.json", "r") as f:
    class_names = json.load(f)

# -----------------------------
# Disease Remedies
# -----------------------------
remedies = {

    "Healthy":
    "The plant is healthy. No treatment is required. Continue proper watering and nutrient management.",

    "Bacterial Spot":
    "Spray copper-based bactericide. Remove infected leaves and avoid overhead watering.",

    "Early Blight":
    "Apply Mancozeb or Copper fungicide every 7 days. Remove infected leaves and improve air circulation.",

    "Late Blight":
    "Apply Chlorothalonil or Mancozeb fungicide immediately. Avoid wet foliage and remove infected leaves.",

    "Leaf Mold":
    "Improve ventilation, reduce humidity, and spray sulfur or copper fungicide.",

    "Septoria Leaf Spot":
    "Remove infected leaves, avoid watering the foliage, and spray copper fungicide weekly.",

    "Spider Mites":
    "Spray Neem oil or insecticidal soap every 5 days until mites disappear.",

    "Target Spot":
    "Apply Mancozeb fungicide and remove infected leaves to stop disease spread.",

    "Yellow Leaf Curl Virus":
    "Control whiteflies using insecticide. Remove severely infected plants immediately.",

    "Mosaic Virus":
    "Remove infected plants immediately and disinfect all gardening tools to prevent transmission."
}

# -----------------------------
# Leaf Detection
# -----------------------------
def is_leaf(path):

    img = cv2.imread(path)

    if img is None:
        return False

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lower = np.array([25,40,40])
    upper = np.array([95,255,255])

    mask = cv2.inRange(hsv, lower, upper)

    ratio = np.sum(mask > 0)/(mask.shape[0]*mask.shape[1])

    return ratio > 0.20


# -----------------------------
# Clean Disease Name
# -----------------------------
def clean_name(name):

    name = name.replace("Tomato", "")
    name = name.replace("Potato", "")
    name = name.replace("Pepper", "")

    name = name.replace("___", " ")
    name = name.replace("__", " ")
    name = name.replace("_", " ")

    name = " ".join(name.split())

    return name.title()

# -----------------------------
# Prediction Function
# -----------------------------
def predict(img_path, language):

    if not is_leaf(img_path):
        return "Not a Leaf","Please upload a plant leaf image.",0

    img = image.load_img(img_path,target_size=(224,224))

    arr = image.img_to_array(img)

    arr = arr/255.0

    arr = np.expand_dims(arr,axis=0)

    prediction = model.predict(arr,verbose=0)

    index = np.argmax(prediction)

    confidence = float(np.max(prediction))*100

    raw_name = class_names[index]
    disease = clean_name(raw_name)
    remedy = remedies.get(
        disease,
        "Maintain plant hygiene and consult an agricultural expert."
    )

    if language!="en":

        translator = Translator(to_lang=language)

        try:
            remedy = translator.translate(remedy)
        except:
            pass

    return disease,remedy,round(confidence,2)


# -----------------------------
# Home Page
# -----------------------------
@app.route("/",methods=["GET","POST"])

def home():

    disease=""

    remedy=""

    confidence=""

    if request.method=="POST":

        file=request.files["file"]

        language=request.form["language"]

        if file:

            os.makedirs(app.config["UPLOAD_FOLDER"],exist_ok=True)

            filepath=os.path.join(
                app.config["UPLOAD_FOLDER"],
                file.filename
            )

            file.save(filepath)

            disease,remedy,confidence=\
                predict(filepath,language)

    return render_template(

        "index.html",

        disease=disease,

        remedy=remedy,

        confidence=confidence

    )


# -----------------------------
# Run
# -----------------------------
if __name__=="__main__":

    app.run(debug=True)