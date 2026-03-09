from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2
import os

app = Flask(__name__)

model = tf.keras.models.load_model("model.h5")
class_names = ['buffalo', 'cattle']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    
    if file:
        filepath = os.path.join("static", file.filename)
        file.save(filepath)

        img = cv2.imread(filepath)
        img = cv2.resize(img, (150,150))
        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img)
        score = tf.nn.softmax(prediction[0])

        label = class_names[np.argmax(score)]
        confidence = round(100 * np.max(score), 2)

        return render_template('index.html',
                               prediction=label,
                               confidence=confidence,
                               image=filepath)

    return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True)