🧠 Brain Tumor Classification using Deep Learning

This project implements a Convolutional Neural Network (CNN) model for classifying brain MRI images into four categories:

Glioma Tumor

Meningioma Tumor

Pituitary Tumor

No Tumor

The goal is to assist in early tumor detection and diagnosis using deep learning techniques.

📂 Project Structure
Brain_Tumor_Classification_/
│── Brain_Tumor_Classification_.ipynb   # Main Jupyter Notebook
│── README.md                            # Project documentation
│── /dataset                             # Dataset (MRI images)
│   ├── /Training
│   │   ├── glioma_tumor/
│   │   ├── meningioma_tumor/
│   │   ├── no_tumor/
│   │   └── pituitary_tumor/
│   ├── /Testing
│   └── /Validation

🚀 Features

Preprocessing MRI images (resizing, normalization).

CNN-based deep learning model for classification.

Training and evaluation on labeled brain MRI dataset.

Visualization of accuracy and loss curves.

Real-time prediction on unseen MRI scans.

📊 Dataset

The dataset consists of brain MRI images organized into Training, Testing, and Validation sets, with four classes:

glioma_tumor

meningioma_tumor

no_tumor

pituitary_tumor

📌 Dataset Source: Brain Tumor MRI Dataset (Kaggle)

🛠️ Installation & Setup
1. Clone the Repository
git clone https://github.com/your-username/Brain_Tumor_Classification.git
cd Brain_Tumor_Classification

2. Install Dependencies

Make sure you have Python 3.8+ and install the required libraries:

pip install -r requirements.txt


Typical dependencies include:

numpy
pandas
matplotlib
seaborn
tensorflow
keras
scikit-learn
opencv-python

3. Run the Notebook
jupyter notebook Brain_Tumor_Classification_.ipynb

📈 Model Training

Images are resized to 150x150 pixels.

CNN layers with ReLU activation and MaxPooling.

Final classification with Softmax activation.

Optimizer: Adam

Loss: categorical_crossentropy

Training progress (accuracy & loss) is plotted for analysis.

🔍 Usage

To test on new MRI scans:

from tensorflow.keras.models import load_model
import cv2
import numpy as np

# Load model
model = load_model("brain_tumor_model.h5")

# Preprocess image
img = cv2.imread("sample_mri.jpg")
img = cv2.resize(img, (150,150))
img = np.expand_dims(img, axis=0) / 255.0

# Predict
prediction = model.predict(img)
classes = ['glioma_tumor','meningioma_tumor','no_tumor','pituitary_tumor']
print("Prediction:", classes[np.argmax(prediction)])

📊 Results

Achieved high classification accuracy on test dataset.

CNN model successfully distinguishes between different tumor types.

Visual results show improved medical image classification.

📌 Future Improvements

Use transfer learning (ResNet, VGG16, EfficientNet).

Hyperparameter tuning for better accuracy.

Deploy model with Flask/Django for real-world usage.

Integrate with IoT devices (Jetson Nano, Raspberry Pi) for real-time detection.

🤝 Contributing

Contributions are welcome!

Fork the repo

Create a new branch (feature-xyz)

Commit changes

Submit a pull request
