
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

st.set_page_config(
    page_title="PCB Defect Detection",
    page_icon="🔍",
    layout="wide"
)

# Application heading
st.title("🔍 PCB Defect Detection System")
st.write("Upload a PCB image to detect manufacturing defects using YOLOv8.")

# Load trained model
@st.cache_resource
def load_model():
    return YOLO("models/YOLOv8s_640/best.pt")

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()

# Image upload
uploaded_file = st.file_uploader(
    "Upload a PCB image",
    type=["jpg", "jpeg", "png"]
)

confidence = st.slider(
    "Detection confidence threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(image)

    if st.button("Detect Defects", type="primary"):

        with st.spinner("Analyzing PCB image..."):

            results = model.predict(
                source=image_array,
                conf=confidence,
                imgsz=640,
                verbose=False
            )

            result = results[0]

            annotated_image = result.plot()
            annotated_image = cv2.cvtColor(
                annotated_image,
                cv2.COLOR_BGR2RGB
            )

        # Display original and detected images
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original PCB Image")
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("Detection Results")
            st.image(annotated_image, use_container_width=True)

        # Detection summary
        st.subheader("Defect Summary")

        boxes = result.boxes

        if boxes is not None and len(boxes) > 0:

            class_counts = {}

            for box in boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                score = float(box.conf[0])

                class_counts[class_name] = (
                    class_counts.get(class_name, 0) + 1
                )

            st.success(f"Detected {len(boxes)} defect(s).")

            for defect, count in class_counts.items():
                st.write(f"**{defect}**: {count}")

            st.subheader("Individual Detections")

            for index, box in enumerate(boxes, start=1):
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                score = float(box.conf[0])

                st.write(
                    f"{index}. {class_name} — "
                    f"Confidence: {score:.2%}"
                )

        else:
            st.info("No defects detected at the selected confidence threshold.")

        # Download annotated image
        output_image = Image.fromarray(annotated_image)

        import io
        image_buffer = io.BytesIO()
        output_image.save(image_buffer, format="PNG")

        st.download_button(
            label="Download Detection Image",
            data=image_buffer.getvalue(),
            file_name="pcb_detection_result.png",
            mime="image/png"
        )

st.divider()
st.caption("PCB Defect Detection | YOLOv8 | Machine Learning Project")
