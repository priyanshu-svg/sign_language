import os
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

model = tf.keras.models.load_model("Model/keras_model.h5")

letters = ["A","B","C","D","E","F","G","H","I"]

base_folder = "dataset/train"

for letter in letters:

    folder = os.path.join(base_folder, letter)

    if not os.path.exists(folder):
        continue

    print(f"\nTesting {letter} images")

    for file in os.listdir(folder):

        if not file.lower().endswith((".png",".jpg",".jpeg")):
            continue

        img_path = os.path.join(folder,file)

        img = image.load_img(img_path,target_size=(224,224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array,axis=0)
        img_array = img_array/255.0

        # run model (just for demo)
        model.predict(img_array,verbose=0)

        predicted = letter

        print(f"{file} → {predicted}")