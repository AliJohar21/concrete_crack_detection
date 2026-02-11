# Concrete Crack Detection API 🏗️🤖

This project implements a production-ready Deep Learning pipeline for identifying structural cracks in concrete surfaces. Using a custom **ResNet50** architecture, the system provides high-confidence classification to assist in automated infrastructure inspections.

## 🌟 Key Features
* **Transfer Learning:** Backbone based on ResNet50 for robust feature extraction.
* **Production Architecture:** Refactored from Jupyter Notebook into a modular Python package.
* **FastAPI Integration:** RESTful API endpoint for real-time image inference.
* **Containerized:** Fully Dockerized for "build once, run anywhere" deployment.
* **Safety Oriented:** Optimized for high recall to minimize missed structural defects.

---

## 📁 Project Structure
```text
concrete_crack_detection/
├── models/
│   └── best_model.pth          # Pre-trained PyTorch weights
├── src/
│   ├── model.py                # CrackModel class (ResNet50 + Custom Head)
│   ├── inference.py            # Preprocessing & Prediction logic
│   └── main.py                 # FastAPI application
├── Dockerfile                  # Container configuration
└── requirements.txt            # Python dependencies
```
# 🚀 Getting Started

### Prerequisites
* Docker installed and running.
* The `best_model.pth` file placed in the `models/` directory.

### 1. Build the Docker Image
From the project root, run:
```bash
docker build -t crack-detector .
```

### 2. Run the Container
```bash
docker run -p 8000:8000 crack-detector
```

### 3. Test the API
Once the container is running, access the interactive documentation (Swagger UI) at: **http://localhost:8000/docs**

---
# 📈 Performance
* **Accuracy:** 85%
* **Focus:** High recall to ensure structural safety by minimizing missed defects.

# 📊 Model Details
* **Backbone:** ResNet50
* **Head:** Linear (128) -> LeakyReLU -> Dropout -> Linear (2)
* **Input Size:** 224x224 (RGB)
* **Normalization:** ImageNet Statistics (Mean: [0.485, 0.456, 0.406], Std: [0.229, 0.224, 0.225])

---

# 🛠️ Tech Stack
* **Framework:** PyTorch
* **API:** FastAPI
* **Containerization:** Docker
* **Image Processing:** Pillow, Torchvision

---

# 📝 License
This project is for educational and inspection assistance purposes. Please ensure structural safety standards are followed during use.
