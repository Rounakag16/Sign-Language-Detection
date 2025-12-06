import cv2
import mediapipe as mp
import numpy as np
import os
import csv
import time

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,  # We only want to detect one hand
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

# Setup CSV
csv_file = 'hand_landmarks.csv'
file_exists = os.path.isfile(csv_file)
# 21 landmarks, each with x, y, z. So 21 * 3 = 63 features
num_features = 21 * 3
headers = ['class'] + [f'feat_{i}' for i in range(num_features)]

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# State variables
collecting = False
current_class = ""
start_time = None

print("Starting Data Collector...")
print("Instructions:")
print("- Enter a class name (e.g., 'A', 'B', 'I_love_you') to start collecting data.")
print("- Press 'q' to stop collecting for the current class.")
print("- Type 'done' to exit the program.")

with open(csv_file, 'a', newline='') as f:
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow(headers) # Write header only if file is new

    while True:
        if not collecting:
            # Prompt user for the class to collect
            user_input = input("\nEnter class to collect (e.g., 'A', 'B', or 'done'): ").strip()
            if user_input.lower() == 'done':
                break
            current_class = user_input
            collecting = True
            print(f"--- Collecting data for class: {current_class} ---")
            print("Press 'q' to stop collecting for this class.")
            start_time = time.time() # Reset timer

        # Read frame from webcam
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break

        # Flip the frame horizontally for a later selfie-view display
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

                # Extract and save landmarks if collecting
                if collecting:
                    # Get landmarks and flatten them
                    landmarks = hand_landmarks.landmark
                    
                    features_raw = []
                    for lm in landmarks:
                        features_raw.append(lm.x)
                        features_raw.append(lm.y)
                        features_raw.append(lm.z)
                    
                    # Ensure we have exactly 63 features
                    if len(features_raw) == num_features:
                        # Write to CSV
                        writer.writerow([current_class] + features_raw)
                    else:
                        print(f"Warning: Unexpected number of features: {len(features_raw)}")

            # Display "Collecting..." text
            if collecting:
                elapsed = int(time.time() - start_time)
                cv2.putText(display_frame, f"COLLECTING: {current_class} ({elapsed}s)", 
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            if collecting:
                cv2.putText(display_frame, "No hand detected", 
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


        # Show the frame
        cv2.imshow('Sign Language Data Collector', display_frame)

        # Key press logic
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q') and collecting:
            collecting = False
            print(f"--- Stopped collecting for class: {current_class} ---")
        elif key == ord('q') and not collecting:
            # Failsafe to exit if stuck
             print("Exiting...")
             break

    # Release resources
    print("Data collection complete. CSV file saved as 'hand_landmarks.csv'.")
    cap.release()
    cv2.destroyAllWindows()
    hands.close()