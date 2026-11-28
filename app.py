import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="MNIST Digit Recognition", page_icon="🔢")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("mnist_model.keras")


model = load_model()

st.title("MNIST Handwritten Digit Recognition")
st.write(
    "Upload an image of a handwritten digit (0-9), "
    "and let the neural network predict it."
)

uploaded_file = st.file_uploader("Upload a digit image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")
    st.image(image, caption="Uploaded Image", width=200)

    arr = np.array(image).astype("float32")

    # Make the digit bright on a dark background (MNIST style).
    bg = np.median(arr)
    if bg > 127:
        arr = 255 - arr
        bg = 255 - bg

    # Remove the paper/background level and stretch what's left to 0-255.
    arr = np.clip(arr - bg, 0, None)
    if arr.max() > 0:
        arr = arr / arr.max() * 255
    arr[arr < 60] = 0  # drop paper texture and shadows
    arr = arr.astype("uint8")

    mask = arr > 0

    if mask.any():
        ys, xs = np.where(mask)
        cropped = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

        digit = Image.fromarray(cropped)
        digit.thumbnail((20, 20), Image.Resampling.LANCZOS)

        canvas = Image.new("L", (28, 28), 0)
        canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))

        st.image(canvas, caption="Processed Image (28x28)", width=150)

        x = np.array(canvas).astype("float32") / 255.0
        predictions = model.predict(x.reshape(1, 28, 28), verbose=0)[0]

        predicted_digit = int(np.argmax(predictions))
        confidence = predictions[predicted_digit] * 100

        st.success(f"Predicted Digit: {predicted_digit}")
        st.write(f"Confidence: {confidence:.2f}%")

        st.subheader("Top 3 Predictions")
        for i in np.argsort(predictions)[::-1][:3]:
            st.write(f"Digit {i}: {predictions[i] * 100:.2f}%")
    else:
        st.error("No digit detected. Please upload another image.")
