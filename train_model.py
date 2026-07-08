from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import tensorflow as tf
import json

# -----------------------
# Dataset Path
# -----------------------
dataset_path = r"C:\Users\Admin\OneDrive\Desktop\plantvillage2\PlantVillage_dataset\PlantVillage"

# -----------------------
# Parameters
# -----------------------
IMG_SIZE = (224,224)

BATCH_SIZE = 32

EPOCHS = 25

# -----------------------
# Data Augmentation
# -----------------------
train_datagen = ImageDataGenerator(

    rescale=1./255,

    validation_split=0.2,

    rotation_range=40,

    zoom_range=0.30,

    shear_range=0.30,

    brightness_range=[0.6,1.4],

    width_shift_range=0.20,

    height_shift_range=0.20,

    horizontal_flip=True,

    fill_mode="nearest"

)

# -----------------------
# Train Generator
# -----------------------
train_generator=train_datagen.flow_from_directory(

    dataset_path,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="categorical",

    subset="training"

)

# -----------------------
# Validation Generator
# -----------------------
validation_generator=train_datagen.flow_from_directory(

    dataset_path,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="categorical",

    subset="validation"

)

# -----------------------
# Clean Class Names
# -----------------------
def clean(name):

    name=name.replace("Tomato","")

    name=name.replace("Potato","")

    name=name.replace("Pepper","")

    name=name.replace("___"," ")

    name=name.replace("__"," ")

    name=name.replace("_"," ")

    return name.strip().title()

class_names=list(train_generator.class_indices.keys())

cleaned=[clean(x) for x in class_names]

with open("class_names.json","w") as f:

    json.dump(cleaned,f)

print(cleaned)

# -----------------------
# MobileNetV2
# -----------------------
base_model=MobileNetV2(

    weights="imagenet",

    include_top=False,

    input_shape=(224,224,3)

)

# Freeze first layers
base_model.trainable=False

# -----------------------
# Build Model
# -----------------------
model=Sequential([

    base_model,

    GlobalAveragePooling2D(),

    Dropout(0.4),

    Dense(256,activation="relu"),

    Dropout(0.3),

    Dense(len(cleaned),activation="softmax")

])

model.compile(

optimizer=Adam(learning_rate=0.0001),

loss="categorical_crossentropy",

metrics=["accuracy"]

)

# -----------------------
# Callbacks
# -----------------------
callbacks=[

EarlyStopping(

monitor="val_loss",

patience=5,

restore_best_weights=True

),

ModelCheckpoint(

"best_model.h5",

save_best_only=True

)

]

# -----------------------
# Train
# -----------------------
history=model.fit(

train_generator,

validation_data=validation_generator,

epochs=EPOCHS,

callbacks=callbacks

)

# -----------------------
# Save Final Model
# -----------------------
model.save("plant_disease_model.h5")

print("\nTraining Completed Successfully")
print("Model Saved")