Number Plate Detection System

A computer vision system for detecting vehicle number plates, extracting plate text using OCR, and performing preliminary plate-condition assessment.

Features
Number plate detection using YOLO
Number plate text recognition using EasyOCR
Image upscaling and contrast enhancement for OCR
Plate condition assessment based on blur, contrast, rust/corrosion, and OCR readability
Character-level damage/uncertainty analysis
Gradio-based interactive demo
Image, video, and webcam inference
Basic automated tests
Technologies Used
Python
OpenCV
YOLO
EasyOCR
NumPy
Gradio
Pytest
Project Structure
number-plate-detection-system/
├── app.py
├── infer.py
├── degradation.py
├── plate_reader.py
├── test_plate_reader.py
└── models/
    └── plate_detector/
        └── weights/
            └── best.pt
How It Works

The system first detects the number plate using a trained YOLO model. The detected plate region is then passed through OCR preprocessing and EasyOCR to extract the plate text.

The system also performs a preliminary condition assessment using image-based signals such as blur, contrast, rust/corrosion, and OCR readability.

For damaged or uncertain characters, the system can provide alternative character possibilities based on commonly confused character shapes.

Current Limitations

This project is currently under development.

The degradation-handling and damaged-character recognition components are best-effort approaches. They do not yet reliably recognize severely damaged or extremely low-resolution number plates.

The condition score is also a heuristic assessment rather than a calibrated measurement against a large labeled dataset.

Future Improvements
Improve detection of heavily degraded number plates
Train using augmented degraded-plate images
Improve OCR accuracy on blurred and faded plates
Develop a trained character-level model for damaged characters
Evaluate the system using a larger labeled test dataset
Improve overall robustness in real-world conditions
Running the Project

Install the required Python dependencies and run the Gradio application with the trained model weights.

python app.py

The project also includes an inference script for processing images, folders, videos, and webcam input.

Status

Work in Progress

The core number-plate detection and OCR pipeline is functional, while the degraded-plate recognition capabilities are still being improved.
