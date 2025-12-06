# Sign Language Recognition System

A real-time American Sign Language (ASL) recognition system that uses MediaPipe for hand landmark detection and TensorFlow/Keras for gesture classification. The system can recognize ASL alphabet signs (A-Z, 0-9, and special characters) in real-time using a webcam.

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
  - [Data Collection](#data-collection)
  - [Training the Model](#training-the-model)
  - [Running Real-time Detection](#running-real-time-detection)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Technical Details](#technical-details)
- [Troubleshooting](#troubleshooting)

## ✨ Features

- **Real-time Hand Gesture Recognition**: Detects and classifies ASL signs in real-time using webcam input
- **MediaPipe Integration**: Uses MediaPipe Hands for robust hand landmark detection
- **Deep Learning Model**: Neural network with dropout layers for gesture classification
- **Interactive Data Collection**: Easy-to-use script for collecting training data
- **Confidence Thresholding**: Only displays predictions above a confidence threshold (60%)
- **FPS Display**: Shows real-time frames per second for performance monitoring

## 📁 Project Structure

```
ml/
├── ML Project/
│   ├── data_collector.py          # Script for collecting hand landmark data
│   ├── train_and_run.py            # Main script for training and inference
│   ├── hand_landmarks.csv          # Collected training data (generated)
│   ├── sign_language_model.h5      # Trained model (generated)
│   ├── sign_classes.npy            # Class labels mapping (generated)
│   ├── asl-abc-poster.jpg          # ASL alphabet reference poster
│   └── venv/                       # Python virtual environment
├── Gesture Image Data/             # Original gesture image dataset
├── Gesture Image Pre-Processed Data/  # Pre-processed gesture images
└── Machine Learning project-document.pdf  # Project documentation
```

## 🔧 Requirements

### Software

- Python 3.7 or higher
- Webcam/camera access
- Windows/Linux/macOS

### Python Packages

The following packages are required (install via pip or use the provided virtual environment):

- `opencv-python` (cv2) - For webcam access and image processing
- `mediapipe` - For hand landmark detection
- `tensorflow` - For deep learning model
- `numpy` - For numerical operations
- `pandas` - For data handling
- `scikit-learn` - For data preprocessing and train/test splitting

## 📦 Installation

1. **Clone or download this repository**

2. **Navigate to the ML Project directory**

   ```bash
   cd "ML Project"
   ```

3. **Set up a virtual environment (recommended)**

   ```bash
   python -m venv venv
   ```

4. **Activate the virtual environment**

   - On Windows:
     ```bash
     venv\Scripts\activate
     ```
   - On Linux/macOS:
     ```bash
     source venv/bin/activate
     ```

5. **Install required packages**

   ```bash
   pip install opencv-python mediapipe tensorflow numpy pandas scikit-learn
   ```

   Or if you have a requirements.txt file:

   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage

### Data Collection

Before training, you need to collect hand landmark data for each sign you want to recognize.

1. **Run the data collection script**

   ```bash
   python data_collector.py
   ```

2. **Follow the on-screen instructions**:

   - Enter the class name (e.g., 'A', 'B', '1', '2', etc.) when prompted
   - Position your hand in front of the webcam showing the sign
   - The script will continuously collect hand landmarks while your hand is visible
   - Press 'q' to stop collecting for the current class
   - Enter 'done' to exit the program

3. **Tips for data collection**:
   - Collect data from multiple angles and lighting conditions
   - Vary hand positions slightly for better generalization
   - Collect at least 100-200 samples per class for good accuracy
   - Ensure good lighting and clear hand visibility

The collected data will be saved to `hand_landmarks.csv` with the format:

- First column: Class label (e.g., 'A', 'B')
- Remaining 63 columns: Hand landmark coordinates (21 landmarks × 3 coordinates: x, y, z)

### Training the Model

1. **Ensure you have collected training data** (see Data Collection above)

2. **Run the training script**

   ```bash
   python train_and_run.py
   ```

   If no trained model exists, the script will automatically:

   - Load the data from `hand_landmarks.csv`
   - Encode class labels
   - Split data into training (80%) and testing (20%) sets
   - Build and train a neural network
   - Save the trained model as `sign_language_model.h5`
   - Save class mappings as `sign_classes.npy`

3. **Training parameters** (can be modified in `train_and_run.py`):
   - Epochs: 50 (with early stopping)
   - Batch size: 32
   - Validation split: 20%
   - Early stopping patience: 5 epochs

### Running Real-time Detection

1. **Run the main script**

   ```bash
   python train_and_run.py
   ```

   If a trained model exists, it will be loaded automatically. Otherwise, training will start first.

2. **Use the detection system**:

   - Position your hand in front of the webcam
   - Show an ASL sign
   - The predicted sign and confidence will be displayed on the screen
   - Press 'q' to quit

3. **Display information**:
   - **Green text**: Predicted sign with confidence percentage (if confidence > 60%)
   - **Red text**: "..." (if confidence is too low or no hand detected)
   - **FPS counter**: Real-time frames per second

## 🧠 Model Architecture

The neural network model uses the following architecture:

```
Input Layer: 63 features (21 hand landmarks × 3 coordinates)
    ↓
Dense Layer: 128 neurons, ReLU activation
    ↓
Dropout: 0.3
    ↓
Dense Layer: 256 neurons, ReLU activation
    ↓
Dropout: 0.3
    ↓
Dense Layer: 128 neurons, ReLU activation
    ↓
Output Layer: N neurons (one per class), Softmax activation
```

**Model Details**:

- **Optimizer**: Adam
- **Loss Function**: Categorical Crossentropy
- **Metrics**: Accuracy
- **Regularization**: Dropout layers (30%) to prevent overfitting
- **Early Stopping**: Monitors validation loss with patience of 5 epochs

## 📊 Dataset

The project includes:

- **Gesture Image Data**: Original gesture images organized by class (A-Z, 0-9, \_)
- **Gesture Image Pre-Processed Data**: Pre-processed versions of the images
- **Hand Landmarks CSV**: Extracted hand landmark features for training

Each class folder contains approximately 1500 images, providing a substantial dataset for training.

## 🔬 Technical Details

### Hand Landmark Detection

- Uses MediaPipe Hands solution
- Detects 21 hand landmarks per hand
- Each landmark has 3 coordinates (x, y, z)
- Total features per sample: 63 (21 × 3)

### Data Processing

- Labels are encoded using `LabelEncoder` from scikit-learn
- One-hot encoding for multi-class classification
- Stratified train-test split to maintain class distribution

### Real-time Processing

- Frame rate: Typically 20-30 FPS depending on hardware
- Confidence threshold: 60% (configurable in code)
- Hand detection confidence: 50% minimum

## 🐛 Troubleshooting

### Webcam Issues

- **Error: Could not open webcam**
  - Ensure your webcam is connected and not being used by another application
  - Check camera permissions in your system settings
  - Try changing the camera index in `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`

### Model Training Issues

- **Dataset is empty**

  - Run `data_collector.py` first to collect training data
  - Ensure `hand_landmarks.csv` exists and contains data

- **Low accuracy**
  - Collect more training data (aim for 200+ samples per class)
  - Ensure good lighting and clear hand visibility during data collection
  - Try adjusting model hyperparameters (epochs, batch size, learning rate)

### Performance Issues

- **Low FPS**
  - Close other applications using the webcam
  - Reduce image resolution in OpenCV if needed
  - Ensure you have a compatible GPU for TensorFlow (optional but recommended)

### Import Errors

- **Module not found**
  - Ensure virtual environment is activated
  - Install missing packages: `pip install <package-name>`
  - Check Python version compatibility (Python 3.7+)

## 📝 Notes

- The model is trained on hand landmarks, not raw images, making it more robust to lighting and background variations
- Confidence threshold of 60% helps filter out uncertain predictions
- The system currently supports single-hand detection
- Model performance depends heavily on the quality and quantity of training data

## 📚 Additional Documentation

For more detailed information about this project, including methodology, experimental results, and analysis, please refer to:

- `Machine Learning project-document.pdf` - Complete project documentation
- `Machine Learning project-document.doc` - Project document in Word format

## 📄 License

This project is part of a Machine Learning course project. Please refer to the project documentation for more details.

## 👥 Contributing

This is an educational project. Feel free to fork and modify for your own learning purposes.

## 🙏 Acknowledgments

- MediaPipe team for the excellent hand tracking solution
- TensorFlow/Keras for the deep learning framework
- ASL community for sign language resources
