import cv2
import numpy as np
import os
import mediapipe as mp # Might need to use a different version, since 0.10.20 causes an error

# Path for data to be exported to (numpy arrays)
DATA_PATH = os.path.join('MP_Data')

# Actions to be detected
actions = np.array(['hello', 'thanks', 'iloveyou'])

# Thirty videos worth of data
num_sequences = 30

# Each video/sequence is 30 frames in length
sequence_length = 30

# Trying to make 1 folder for each action (hello, thanks, i love you). Within each folder will be a subfolder for each sequence of actions (0-29).
# Folder structure:

# Hello

## 0
## 1
## 2
## .
## .
## .
## 29

# Thanks

# I love you

for action in actions:
    for sequence in range(num_sequences):
        try:
            os.makedirs(os.path.join(DATA_PATH, action, str(sequence)))
        except:
            pass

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

# Video Capture
cap = cv2.VideoCapture(0) # Accessing webcam (Video Capture Device 0)

# Set mediapipe model
with mp_holistic.Holistic(min_detection_confidence = 0.5,
min_tracking_confidence = 0.5) as holistic: # Makes an initial detection and then tracks the keypoints using the given initial detection and tracking confidence values

    # Loop through actions
    for action in actions:
        # Loop through sequences (videos)
        for sequence in range(num_sequences):
            # Loop through frames
            for frame_num in range(sequence_length):

                ret, frame = cap.read() # Read the current frame from the webcam

                # Making detections
                image, results = mediapipe_detection(frame, holistic)
                print(results)

                # Draw landmarks
                draw_styled_landmarks(image, results)

                # Apply collection logic to output text to camera feed
                # Pause for 2 seconds if we are at the first frame of the sequence
                if frame_num == 0:
                    cv2.putText(image, 'STARTING COLLECTION', (120, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4, cv2.LINE_AA)
                    cv2.putText(image, 'Collecting frames for {} VIDEO NUMBER {}'.format(action, sequence), (15, 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    cv2.waitKey(2000) # 2 second pause
                else:
                    cv2.putText(image, 'Collecting frames for {} VIDEO NUMBER {}'.format(action, sequence), (15, 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

                # Exporting keypoints
                keypoints = extract_keypoints(results)
                npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
                np.save(npy_path, keypoints)

                cv2.imshow('OpenCV Feed', image) # Show the frame which was read to screen

                # Breaks out of the loop if q is pressed
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break

    cap.release() # Releases webcam
    cv2.destroyAllWindows() # Closes the frame