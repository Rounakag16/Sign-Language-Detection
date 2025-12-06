import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import time

# --- Constants ---
MODEL_PATH = 'sign_language_model.h5'
CLASSES_PATH = 'sign_classes.npy'
DATA_PATH = 'hand_landmarks.csv'
NUM_FEATURES = 21 * 3 # 21 landmarks * 3 coordinates (x, y, z)

# --- 1. Training Function ---
def train_model():
    if not os.path.exists(DATA_PATH):
        print(f"Training data not found at {DATA_PATH}. Please run data_collector.py first.")
        return None, None

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    
    if df.empty:
        print("Dataset is empty. Please collect data.")
        return None, None

    # Separate features (X) and labels (y)
    X = df.iloc[:, 1:].values  # All rows, all columns *except* the first (class)
    y = df.iloc[:, 0].values   # All rows, first column (class)

    print(f"Dataset shape: X={X.shape}, y={y.shape}")

    # Encode labels (e.g., 'A' -> 0, 'B' -> 1)
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    
    # Save the class names for later use
    np.save(CLASSES_PATH, encoder.classes_)
    
    # One-hot encode the labels
    num_classes = len(encoder.classes_)
    y_one_hot = to_categorical(y_encoded, num_classes=num_classes)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_one_hot, test_size=0.2, random_state=42, stratify=y_one_hot)

    print("Building model...")
    # --- Define the Keras Model ---
    model = Sequential([
        # Input layer: 63 features
        Dense(128, activation='relu', input_shape=(NUM_FEATURES,)),
        Dropout(0.3),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(128, activation='relu'),
        # Output layer: one node per class
        Dense(num_classes, activation='softmax')
    ])

    # Compile the model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # Train the model
    print("Training model...")
    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]
    )

    # Save the trained model
    model.save(MODEL_PATH)
    print(f"Model trained and saved as {MODEL_PATH}")
    
    return model, encoder.classes_

# --- 2. Real-time Detection Function ---
def run_detection(model, classes):
    print("Starting real-time sign detection...")
    
    # Initialize MediaPipe Hands
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    frame_count = 0
    start_time = time.time()
    fps = 0
    
    current_prediction = ""
    confidence = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break
            
        frame_count += 1
        
        # Flip the frame horizontally for a selfie-view
        frame = cv2.flip(frame, 1)
        # Convert the BGR image to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame and find hands
        results = hands.process(rgb_frame)
        
        display_frame = frame.copy()

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw landmarks
                mp_drawing.draw_landmarks(
                    display_frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS)

                # Extract features
                landmarks_raw = []
                for lm in hand_landmarks.landmark:
                    landmarks_raw.append(lm.x)
                    landmarks_raw.append(lm.y)
                    landmarks_raw.append(lm.z)

                if len(landmarks_raw) == NUM_FEATURES:
                    # Prepare for prediction
                    features = np.array(landmarks_raw).reshape(1, -1)
                    
                    # Get prediction
                    prediction_array = model.predict(features, verbose=0) # Set verbose=0 to prevent print spam
                    
                    # Get the most likely class
                    predicted_index = np.argmax(prediction_array)
                    confidence = prediction_array[0][predicted_index]
                    current_prediction = classes[predicted_index]
        
            # Display the prediction on the frame
            if confidence > 0.6: # Only show prediction if confidence is high
                text = f"{current_prediction} ({confidence * 100:.1f}%)"
                cv2.putText(display_frame, text, (10, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            else:
                 cv2.putText(display_frame, "...", (10, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)


        # Calculate and display FPS
        end_time = time.time()
        if (end_time - start_time) > 0:
            fps = frame_count / (end_time - start_time)
        cv2.putText(display_frame, f"FPS: {fps:.2f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Reset counter every second to keep FPS current
        if (end_time - start_time) > 1:
            frame_count = 0
            start_time = time.time()

        # Show the frame
        cv2.imshow('Sign Language Detector', display_frame)

        # Break the loop on 'q'
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("Detection stopped.")

# --- 3. Main execution ---
if __name__ == "__main__":
    model = None
    classes = None

    # Check if model and classes file exist
    if os.path.exists(MODEL_PATH) and os.path.exists(CLASSES_PATH):
        print("Found existing model. Loading...")
        try:
            model = load_model(MODEL_PATH)
            classes = np.load(CLASSES_PATH, allow_pickle=True)
            print("Model and classes loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Will attempt to retrain...")
            model, classes = train_model()
    else:
        print("No trained model found. Starting training process...")
        model, classes = train_model()

    # If model is successfully trained or loaded, run detection
    if model is not None and classes is not None:
        run_detection(model, classes)
    else:
        print("Failed to load or train model. Exiting.")