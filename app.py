
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# ---------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="centered"
)

# ---------------------------------
# 2. LOAD TRAINED CNN MODEL
# ---------------------------------

MODEL_PATH = Path(__file__).parent / "traffic_sign_cnn.keras"

@st.cache_resource
def load_cnn_model():
    return tf.keras.models.load_model(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Model file not found!")
    st.stop()

model = load_cnn_model()

# ---------------------------------
# 3. ORIGINAL CLASS MAPPING
# ---------------------------------

class_names = [
    0, 1, 10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 2, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 3, 30, 31, 32, 33, 34, 35,
    36, 37, 38, 39, 4, 40, 41, 42, 5, 6, 7, 8, 9
]

class_mapping = {
    index: class_id
    for index, class_id in enumerate(class_names)
}

# ---------------------------------
# 4. TRAFFIC SIGN NAMES
# ---------------------------------

traffic_sign_names = {
    0: "Speed limit (20 km/h)",
    1: "Speed limit (30 km/h)",
    2: "Speed limit (50 km/h)",
    3: "Speed limit (60 km/h)",
    4: "Speed limit (70 km/h)",
    5: "Speed limit (80 km/h)",
    6: "End of speed limit (80 km/h)",
    7: "Speed limit (100 km/h)",
    8: "Speed limit (120 km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 tons",
    11: "Right-of-way at next intersection",
    12: "Priority road",
    13: "Yield",
    14: "STOP",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 tons"
}

# ---------------------------------
# 5. APP HEADER
# ---------------------------------

st.title("🚦 Traffic Sign Recognition")

st.write(
    "Upload a traffic sign image and "
    "our CNN model will identify it."
)

st.divider()

# ---------------------------------
# 6. IMAGE UPLOADER
# ---------------------------------

uploaded_file = st.file_uploader(
    "Upload Traffic Sign Image",
    type=["jpg", "jpeg", "png"]
)

# ---------------------------------
# 7. IMAGE PROCESSING
# ---------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Traffic Sign",
        width=300
    )

    if st.button("Predict Traffic Sign", type="primary"):

        with st.spinner("Analysing traffic sign..."):

            # Resize image
            resized_image = image.resize((32, 32))

            # Convert image into NumPy array
            image_array = np.array(
                resized_image,
                dtype=np.float32
            )

            # Normalize pixels
            image_array = image_array / 255.0

            # Add batch dimension
            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # CNN prediction
            predictions = model.predict(
                image_array,
                verbose=0
            )

            # Get predicted index
            predicted_index = np.argmax(
                predictions[0]
            )

            # Convert to original class ID
            predicted_class = class_mapping[
                predicted_index
            ]

            # Get traffic sign name
            sign_name = traffic_sign_names[
                predicted_class
            ]

            # Calculate confidence
            confidence = (
                np.max(predictions[0]) * 100
            )

        # ---------------------------------
        # 8. DISPLAY RESULT
        # ---------------------------------

        st.success("Prediction completed!")

        st.subheader("Prediction Result")

        st.markdown(f"## 🚦 {sign_name}")

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        st.caption(
            f"Traffic Sign Class ID: {predicted_class}"
        )

        st.divider()

        # ---------------------------------
        # 9. TOP 5 PREDICTIONS
        # ---------------------------------

        st.subheader("Top 5 Predictions")

        probabilities = predictions[0]

        top_5_indices = np.argsort(
            probabilities
        )[-5:][::-1]

        for index in top_5_indices:

            original_class = class_mapping[index]

            name = traffic_sign_names[original_class]

            probability = probabilities[index] * 100

            st.write(
                f"**{name}** — {probability:.2f}%"
            )

            st.progress(
                float(probabilities[index])
            )

# ---------------------------------
# 10. FOOTER
# ---------------------------------

st.divider()

st.caption(
    "Built using CNN | GTSRB Dataset | "
    "43 Traffic Sign Classes"
)
