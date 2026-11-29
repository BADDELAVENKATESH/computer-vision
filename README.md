# AI-Powered Smart Surveillance and Object Detection System

An intelligent computer vision-based surveillance application that uses image processing, artificial intelligence, and deep learning techniques to detect objects, recognize faces, track movement, and extract text from images.

The project provides an interactive web dashboard built using Streamlit to access and visualize different computer vision functionalities.

---

## 👨‍💻 Authors

**1. Venkatesh**  
**2. Sandeep Kumar**

---

## 📌 Project Overview

The AI-Powered Smart Surveillance and Object Detection System is designed to improve surveillance and visual monitoring using computer vision technologies.

The application processes images and video frames to perform various operations, including object detection, face detection, motion detection, object tracking, image segmentation, feature extraction, and Optical Character Recognition (OCR).

It integrates multiple computer vision techniques into a single dashboard, making the system easy to operate and monitor.

---

## 🎯 Project Objectives

- Develop an intelligent computer vision-based surveillance system.
- Process and enhance digital images.
- Identify objects and human faces.
- Detect movement in video frames.
- Track selected objects across video frames.
- Extract meaningful features from images.
- Extract readable text using OCR.
- Provide an interactive dashboard for visualizing results.

---

## 🚀 Key Features

### 1. Image Processing
- Image loading and resizing.
- Grayscale conversion.
- Image enhancement.
- Processed image visualization.

### 2. Image Segmentation
- Canny edge detection.
- Binary thresholding.
- Contour detection.
- Object boundary visualization.

### 3. Feature Extraction
- Histogram of Oriented Gradients (HOG).
- Image statistical feature extraction.
- Feature analysis.

### 4. Face Detection
- Haar Cascade classifier.
- Human face detection.
- Face boundary visualization.

### 5. Object Detection
- YOLO-based object detection.
- Multiple object identification.
- Confidence score display.
- Detection result visualization.

### 6. Motion Detection
- Background subtraction.
- Motion identification.
- Contour-based motion detection.
- Optical flow visualization.

### 7. Object Tracking
- CSRT object tracking algorithm.
- Object selection using a bounding box.
- Frame-by-frame object tracking.
- Tracking result visualization.

### 8. OCR Text Detection
- Image preprocessing.
- Grayscale conversion.
- Image thresholding.
- Text extraction using Tesseract OCR.

### 9. Interactive Dashboard
- Streamlit-based web interface.
- Navigation between computer vision modules.
- Image and video input.
- Processed output visualization.
- Interactive controls.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image and video processing |
| NumPy | Numerical operations |
| Scikit-image | HOG feature extraction |
| Ultralytics YOLO | Object detection |
| Haar Cascade | Face detection |
| Tesseract OCR | Text recognition |
| Pytesseract | Python integration for OCR |
| Streamlit | Interactive web dashboard |
| Matplotlib | Visualization |
| Git and GitHub | Version control |

---

## 📂 Project Structure

```text
AI_Smart_Surveillance_System/
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dashboard/
│   ├── __init__.py
│   ├── home.py
│   └── visualization.py
│
├── modules/
│   ├── __init__.py
│   ├── image_processing.py
│   ├── image_segmentation.py
│   ├── feature_extraction.py
│   ├── face_detection.py
│   ├── object_detection.py
│   ├── motion_detection.py
│   ├── object_tracking.py
│   └── ocr_detection.py
│
├── models/
│   ├── haarcascade_frontalface_default.xml
│   └── yolov8n.pt
│
├── static/
│   └── style.css
│
├── dataset/
│
├── outputs/
│
├── tests/
│
├── documentation/
│   └── diagrams/
│
└── utils/
    ├── __init__.py
    ├── image_utils.py
    └── video_utils.py
```

---

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/BADDELAVENKATESH/computer-vision-project-.git
```

### Step 2: Navigate to the Project Folder

```bash
cd computer-vision-project-
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Install Tesseract OCR

Install Tesseract OCR on Windows.

After installation, ensure that the executable path is correctly configured in:

```text
modules/ocr_detection.py
```

Default installation path:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

### Step 7: Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

---

## 🖥️ How to Use

1. Start the Streamlit application.
2. Open the dashboard in your browser.
3. Select the required computer vision module from the sidebar.
4. Upload an image or video where applicable.
5. Execute the selected operation.
6. View the processed results and detection information.

---

## 🧪 Testing

The project includes individual test scripts and test cases for validating computer vision functionalities.

Example:

```bash
python test_image.py
python test_face.py
python test_object.py
python test_motion.py
python test_ocr.py
python test_tracking.py
```

Run the relevant test scripts after installing the dependencies and configuring the required models.

---

## 🔮 Future Enhancements

- Real-time camera-based monitoring.
- Improved object classification.
- Advanced object tracking.
- Automated event notifications.
- Surveillance event history.
- Database integration.
- Advanced dashboard analytics.
- Improved detection performance.

---

## 🔐 Privacy and Responsible Use

This project is intended for educational and authorized surveillance applications.

Users should obtain appropriate permission before processing images, videos, or camera feeds containing other people and should handle collected information responsibly.

---

## 👨‍💻 Developed By

**Venkatesh , md.ibrahim, ganesh reddy, bharath kumar**
##Special thanks to
**Sandeep Kumar SankaraGuptham**

AI-Powered Smart Surveillance and Object Detection System

---

## 📌 GitHub Repository

https://github.com/BADDELAVENKATESH/computer-vision-project-
