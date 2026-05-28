# AI-Powered Baby Illness and Disease Monitor

A multimodal infant monitoring system built with Streamlit, Flask, TensorFlow, and audio feature extraction. This project combines two independent inference pipelines: an audio-based baby cry classifier and a computer-vision-based infant skin symptom detector. The audio module classifies five distress categories, while the image module detects visual symptoms such as jaundice and rash through a browser-based front end.

**Local Demo:**
- Audio app: `streamlit run app.py`
- Image backend: `python image_app.py`
- Image UI: open `index.html` after the Flask server starts

---

## Table of Contents

- [Features](#features)
- [Technology Stack](#technology-stack)
- [Installation](#installation)
- [Environment Variables](#environment-variables)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [API Endpoints](#api-endpoints)
- [Model Notes](#model-notes)
- [Security](#security)
- [Contributing](#contributing)
- [Acknowledgments](#acknowledgments)
- [References](#references)

---

## Features

### Audio-Based Cry Classification
- Streamlit-based upload and inference interface
- Loads the trained audio model from `best_baby_cry_model_v2.pkl`
- Extracts MFCC, delta, delta-delta, spectral, chroma, tonnetz, pitch, and tempo features from uploaded audio
- Predicts one of five distress classes:
  - Belly pain
  - Cold/Hot
  - Discomfort
  - Hungry
  - Tired
- Displays prediction confidence and class probabilities
- Designed for real-time, non-invasive infant distress screening

### Image-Based Symptom Detection
- Flask backend for vision inference
- Browser frontend in `index.html`
- Uses the TensorFlow SavedModel stored in `baby_image_model/`
- Detects infant visual symptoms from uploaded images
- Supports the project’s image diagnosis workflow for jaundice and rash classification
- Returns label, confidence, and full probability breakdown

### User Interface
- Clean Streamlit UI for audio predictions
- Simple HTML/CSS upload page for image classification
- Minimal local setup with no external API dependency
- Ready for GitHub and local deployment

---

## Technology Stack

### Backend
- **Python** - Core application language
- **Streamlit** - Audio inference interface
- **Flask** - Image inference API
- **TensorFlow** - Deep learning model loading and inference
- **Joblib** - Loading the saved audio model bundle

### Audio Processing
- **Librosa** - Audio loading and feature extraction
- **NumPy** - Numerical operations
- **Matplotlib** - Audio waveform/visual rendering support
- **Pillow** - Image utilities used by both modules

### Frontend
- **HTML5** - Image upload interface
- **CSS3** - Custom styling for the image page
- **JavaScript** - Fetch-based request handling in `index.html`

---

## Installation

### Prerequisites
- Python 3.9 or higher
- pip
- A local copy of this repository with the model files intact

### Setup Instructions

1. Clone the repository
```bash
git clone https://github.com/yourusername/ai-baby-monitor.git
cd ai-baby-monitor
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Make sure the following files are present in the project root:
```text
app.py
image_app.py
index.html
best_baby_cry_model_v2.pkl
baby_image_model/
```

4. Run the audio app
```bash
streamlit run app.py
```

5. In a second terminal, run the image backend
```bash
python image_app.py
```

6. Open `index.html` in your browser for the image interface

---

## Environment Variables

This project does not require external API keys or cloud environment variables for local inference.

If you later deploy the project, you may optionally add your own configuration for host/port settings or production WSGI deployment.

---

## Project Structure

```text
ai-baby-monitor/
├── app.py                       # Streamlit audio inference app
├── image_app.py                 # Flask image inference backend
├── index.html                   # Browser frontend for image upload
├── best_baby_cry_model_v2.pkl   # Trained audio model bundle
├── baby_image_model/            # TensorFlow SavedModel for image inference
│   ├── saved_model.pb
│   ├── fingerprint.pb
│   └── variables/
│       ├── variables.index
│       └── variables.data-00000-of-00001
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
└── .gitignore                   # Ignored files
```

> Note: the ZIP also contains training/conversion scripts and duplicate model variants, but they are not required for running the final project and are intentionally excluded from the deployment repository.

---

## Usage

### Audio Module
1. Run:
```bash
streamlit run app.py
```
2. Upload a baby cry audio file.
3. The app extracts acoustic features and predicts the distress class.
4. Review the probability chart and predicted label.

### Image Module
1. Run:
```bash
python image_app.py
```
2. Keep the Flask server running on `http://127.0.0.1:5000`.
3. Open `index.html` in your browser.
4. Upload a baby image and click **Analyze Image**.
5. The page sends the file to `/predict` and shows the returned diagnosis.

---

## API Endpoints

### Audio
The Streamlit module is UI-driven and does not expose REST endpoints.

### Image Backend
- `GET /` - Health/home page served by Flask
- `POST /predict` - Accepts an uploaded image and returns JSON prediction output

Example response:
```json
{
  "label": "jaundice",
  "confidence": 0.6927,
  "all_probs": {
    "jaundice": 0.6927,
    "rash": 0.0833
  }
}
```

---

## Model Notes

The accompanying paper describes the project as a multimodal infant monitoring system that combines cry analysis and visual symptom detection.

- The audio system uses a trained classifier bundle saved as `best_baby_cry_model_v2.pkl`.
- The image system loads the TensorFlow SavedModel from `baby_image_model/`.
- The paper reports strong visual performance for the image branch and discusses the limitations of audio-only cry classification, which is why the project is designed to support both modalities.

---

## Security

- No user credentials are stored in the repository.
- The application runs locally by default.
- Uploaded files are processed in memory for inference.
- For production use, add proper file validation, request limits, and server hardening before public deployment.

---

## Contributing

Contributions are welcome. Please keep the structure of the two inference paths intact:

1. Audio inference in `app.py`
2. Image inference in `image_app.py`
3. Browser frontend in `index.html`

When updating models, make sure the filenames referenced in the code continue to match the files stored in the repository.

---

## Acknowledgments

- This project is based on the AI-Powered Baby Illness and Disease Monitor paper included with the submission.
- Thanks to Vishwakarma Institute of Technology, Pune, for academic support and project guidance.
- The workflow and evaluation summary were informed by the accompanying project PDF and repository archive.

---

## References

[1] AI-Powered Baby Illness and Disease Monitor, project paper included with this submission.
[2] Baby Crying Sounds dataset, as referenced in the paper.
[3] TensorFlow SavedModel and Streamlit/Flask application files included in the project archive.
