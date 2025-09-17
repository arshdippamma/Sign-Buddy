import cv2
import numpy as np
import os
import mediapipe as mp # Might need to use a different version, since 0.10.20 causes an error
from tensorflow.keras.models import load_model

MODEL_DIR = "saved_models"
DATA_DIR  = "saved_data"

model = load_model(os.path.join(MODEL_DIR, "sign_model.h5"))
actions = np.load(os.path.join(DATA_DIR, "actions.npy"), allow_pickle=True)

# Initializing Mediapipe Holistic Model
mp_holistic = mp.solutions.holistic # Holistic model
mp_drawing = mp.solutions.drawing_utils # Drawing utilities

# Mediapipe Detection Function
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Colour conversion from BGR to RGB
    image.flags.writeable = False # Makes image unwriteable
    results = model.process(image) # Makes prediction using mediapipe
    image.flags.writeable = True # Makes image writeable
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) # Colour Conversion from RGB to BGR
    
    return image, results

# Basic Function to Draw Landmarks on the Camera Feed
def draw_landmarks(image, results):
    mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS) # Draw face connections (Might need to use FACEMESH_CONTOURS instead)
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS) # Draw pose connections
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS) # Draw left hand connections
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS) # Draw right hand connections

# Function to Draw Landmarks on the Camera Feed with Customized Stylization
def draw_styled_landmarks(image, results):
    # Draw face connections (Might need to use FACEMESH_CONTOURS instead)
    mp_drawing.draw_landmarks(image, results.face_landmarks,
                                mp_holistic.FACEMESH_TESSELATION,
                                mp_drawing.DrawingSpec(color = (80, 110, 10), thickness = 1, circle_radius = 1),
                                mp_drawing.DrawingSpec(color = (80, 256, 121), thickness = 1, circle_radius = 1)
    )

    # Draw pose connections
    mp_drawing.draw_landmarks(image, results.pose_landmarks,
                                mp_holistic.POSE_CONNECTIONS,
                                mp_drawing.DrawingSpec(color = (80, 22, 10), thickness = 2, circle_radius = 4),
                                mp_drawing.DrawingSpec(color = (80, 44, 121), thickness = 2, circle_radius = 2)
    )

    # Draw left hand connections
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks,
                                mp_holistic.HAND_CONNECTIONS,
                                mp_drawing.DrawingSpec(color = (121, 22, 76), thickness = 2, circle_radius = 4),
                                mp_drawing.DrawingSpec(color = (121, 44, 250), thickness = 2, circle_radius = 2)
    )

    # Draw right hand connections
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks,
                                mp_holistic.HAND_CONNECTIONS,
                                mp_drawing.DrawingSpec(color = (245, 117, 66), thickness = 2, circle_radius = 4),
                                mp_drawing.DrawingSpec(color = (245, 66, 230), thickness = 2, circle_radius = 2)
    )

# Extracting the keypoint (landmark) values from the frame and returning it as a flattened array if they exist. Otherwise, fall back on numpy 0s array based on number of possible landmarks for each set
def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
    left_hand = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    right_hand = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)

    return np.concatenate([pose, face, left_hand, right_hand])

def probability_visualization(res, actions, input_frame, colours):
    output_frame = input_frame.copy()
    
    # Loop through results (probabilities) and dynamically position the rectangle/text and change the colour based on which action has the highest probability
    for num, prob in enumerate(res):
        cv2.rectangle(output_frame, (0, 60 + num * 40), (int(prob * 100), 90 + num * 40), colours[num], -1)
        cv2.putText(output_frame, actions[num], (0, 85 + num * 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

    return output_frame

# Detection variables
sequence = [] # Collect all 30 frames before sending to model for predictions
sentence = [] # To concatenate predictions to form sentences
predictions = [] # Holds last 10 predictions and uses numpy.unique() function to make sure the last 10 predictions are the same to improve stability
threshold = 0.4 # Only render predictions with probability above the threshold
res = np.zeros(len(actions), dtype=np.float32) # Initialize res so it can be used safely even before 30 frames are collected

colours = [(245, 117, 16), (117, 245, 16), (16, 117, 245)]

# Video Capture
cap = cv2.VideoCapture(0) # Accessing webcam (Video Capture Device 0)

# Set mediapipe model
with mp_holistic.Holistic(min_detection_confidence = 0.5,
min_tracking_confidence = 0.5) as holistic: # Makes an initial detection and then tracks the keypoints using the given initial detection and tracking confidence values

    while cap.isOpened(): # Looping as long as we are accessing the webcam
        ret, frame = cap.read() # Read the current frame from the webcam

        # Making detections
        image, results = mediapipe_detection(frame, holistic)

        # Draw landmarks
        draw_styled_landmarks(image, results)

        # Prediction logic - make predictions based on last 30 frames
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-30:]

        if len(sequence) == 30:
            res = model.predict(np.expand_dims(sequence, axis=0))[0]
            predictions.append(np.argmax(res))
            print(actions[np.argmax(res)])

            # Visualization logic
            if np.unique(predictions[-10:])[0] == np.argmax(res):
                # If the prediction is greater than the threshold, enter block
                if res[np.argmax(res)] > threshold:
                    # Need len(sentence) > 0 to perform next check in nested if statement
                    if len(sentence) > 0:
                        # Making sure current action does not match last action in sentence to avoid including the same action multiple times in a row
                        if actions[np.argmax(res)] != sentence[-1]:
                            sentence.append(actions[np.argmax(res)])
                    # Nothing in sentence array, so we can simply append without worrying about last action
                    else:
                        sentence.append(actions[np.argmax(res)])

            if len(sentence) > 5:
                sentence = sentence[-5:] # Only keeping the last 5 values to avoid having a massive array

            # Visualizing action probabilities
            image = probability_visualization(res, actions, image, colours)

        # Putting rectangle at top of screen for sentences to be displayed
        cv2.rectangle(image, (0, 0), (640, 40), (245, 117, 16), -1)
        
        # Rendering sentence
        cv2.putText(image, ' '.join(sentence), (3, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('OpenCV Feed', image) # Show the frame which was read to screen

        # Breaks out of the loop if q is pressed
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release() # Releases webcam
    cv2.destroyAllWindows() # Closes the frame
