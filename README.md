 # Number Plate Detection System

A computer vision project for detecting vehicle number plates, reading plate text using OCR, and performing a preliminary assessment of plate condition.

## Features

* Number plate detection using YOLO
* Number plate text recognition using EasyOCR
* Image upscaling and contrast enhancement for OCR
* Preliminary plate condition assessment using:

  * Blur
  * Contrast
  * Rust/corrosion
  * OCR readability
* Character-level damage and uncertainty analysis
* Alternative character suggestions for uncertain characters
* Gradio-based interactive demo
* Image, video, and webcam inference
* Automated tests for character segmentation and completeness scoring

## Technologies Used

* Python
* OpenCV
* YOLO
* EasyOCR
* NumPy
* Gradio
* Pytest

## Project Structure

```text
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
```

## How It Works

The system first detects the number plate using a trained YOLO model.

The detected plate is then processed using OCR preprocessing and EasyOCR to extract the plate text. The OCR pipeline uses upscaling and contrast enhancement to improve recognition on small or low-contrast plate images.

The system also performs a preliminary condition assessment using image-based signals such as blur, contrast, rust/corrosion, and OCR readability.

For uncertain characters, the system can provide alternative character possibilities based on commonly confused character shapes, if they are degraded.

## Current Limitations

This project is currently under development.

The degradation-handling and damaged-character recognition components are best-effort approaches. They do not yet reliably recognize severely damaged or extremely low-resolution number plates.

The plate condition score is also a heuristic assessment and has not yet been calibrated against a large labeled dataset.

## Future Improvements

* Improve detection on heavily degraded number plates
* Train using augmented degraded-plate images
* Improve OCR accuracy on blurred and faded plates
* Develop a trained character-level model for damaged characters
* Evaluate the system using a larger labeled test dataset
* Improve robustness in real-world conditions

## Running the Project

Install the required Python dependencies and make sure the trained model weights are available at:

```text
models/plate_detector/weights/best.pt
```

Run the Gradio application with:

```bash
python app.py
```

The project also includes `infer.py` for processing images, folders, videos, and webcam input.

## Status

 **Work in Progress**

The core number-plate detection and OCR pipeline is functional. The degraded-plate recognition and damaged-character capabilities are still being improved.
