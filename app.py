import streamlit as st
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Load a more accurate YOLOv8 Model
model = YOLO("yolov8s.pt")  # Upgrade to 'yolov8m.pt' or 'yolov8l.pt' for even better accuracy

# Streamlit UI
st.title("🔍 Real Time Object Detecting And Identification Using Neural Networks")
st.write("Upload an image or use your webcam for real-time object detection.")

# Sidebar for selection
option = st.sidebar.radio("Choose Input Method", ["Upload Image", "Live Webcam"])

# Upload Image Option
if option == "Upload Image":
    uploaded_file = st.file_uploader("📤 Choose an image...", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)
        
        # Resize for better detection (Optional: Helps model perform better)
        image = cv2.resize(image, (640, 640))
        
        # Detect Objects with confidence threshold
        results = model(image, conf=0.3)  # Adjust confidence threshold if needed
        
        for result in results:
            image = result.plot()
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        st.image(image, caption="🖼️ Detected Objects", use_container_width=True)
        st.success("✅ Object detection completed!")

# Live Webcam Streaming
elif option == "Live Webcam":
    st.warning("🎥 Starting live webcam feed...")
    cap = cv2.VideoCapture(0)
    frame_window = st.empty()

    if 'stop_webcam' not in st.session_state:
        st.session_state.stop_webcam = False
    
    exit_button = st.button('❌ Exit Live Webcam', key='exit_webcam_unique')

    while cap.isOpened():
        if exit_button:
            break
        ret, frame = cap.read()
        if not ret:
            st.error("❌ Failed to capture image from webcam.")
            break
        
        frame = cv2.resize(frame, (480, 480))  # Reduce frame size for faster processing
        results = model(frame, conf=0.25, iou=0.45)  # Lower confidence and adjust IoU for speed  # Adjust confidence threshold
        
        for result in results:
            frame = result.plot()
        
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_window.image(frame, channels="RGB")  # Avoid unnecessary scaling
    
    cap.release()
    cv2.destroyAllWindows()
    st.session_state.stop_webcam = False
    st.success('📷 Live webcam feed stopped successfully!')

