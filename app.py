import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

model = tf.keras.models.load_model("mnist_model.keras")

st.set_page_config(
    page_title="MNIST Digit Recognition",
    page_icon="🔢"
)

st.title("MNIST Handwritten Digit Recognition")

st.write(
    "Upload an image of a handwritten digit (0-9), "
    "and let the neural network predict it."
)

uploaded_file = st.file_uploader(
    "Upload a digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.image(image, caption="Uploaded Image", width=200)

    image = ImageOps.invert(image)
    image = ImageOps.autocontrast(image)
    image = image.point(lambda p: 255 if p > 50 else 0)

    bbox = image.getbbox()

    if bbox:
        image = image.crop(bbox)
        image.thumbnail((20, 20))

        canvas = Image.new("L", (28, 28), 0)

        x = (28 - image.width) // 2
        y = (28 - image.height) // 2

        canvas.paste(image, (x, y))

        image_array = np.array(canvas).astype("float32") / 255.0
        image_array = image_array.reshape(1, 28, 28)

        predictions = model.predict(image_array, verbose=0)

        predicted_digit = np.argmax(predictions)
        confidence = np.max(predictions) * 100

        st.image(canvas, caption="Processed Image (28x28)", width=150)

        st.success(f"Predicted Digit: {predicted_digit}")
        st.write(f"Confidence: {confidence:.2f}%")

    else:
        st.error("No digit detected. Please upload another image.")
