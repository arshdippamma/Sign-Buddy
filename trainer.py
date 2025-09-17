import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential # To build sequential neural network
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import TensorBoard # For logging to monitor model during training

# Path for data to be exported to (numpy arrays and model)
DATA_PATH = os.path.join('MP_Data')
MODEL_DIR = "saved_models"
DATA_DIR  = "saved_data"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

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

label_map = {label:num for num, label in enumerate(actions)}

sequences, labels = [], []

# Looping through all sequences of all actions
for action in actions:
    for sequence in range(num_sequences):
        window = []

        # Loop through frames and load, then appending to window
        for frame_num in range(sequence_length):
            res = np.load(os.path.join(DATA_PATH, action, str(sequence), "{}.npy".format(frame_num)))
            window.append(res)
        
        # Append window for given sequence to sequences array
        # At the end, the sequences array will have all 90 sequences. 
        # Each sequence has 30 frames and each frame has 1662 keypoints (might be filled with zeroes if they are not in frame).
        sequences.append(window)

        # Append label for given action to labels by parsing label map
        # Labels array should be in the form of 90 sequences, 3 actions
        labels.append(label_map[action])

x = np.array(sequences)

# Converting to binary representation
# [1, 0, 0] = Hello, [0, 1, 0] = Thank you, [0, 0, 1] = I love you
y = to_categorical(labels).astype(int)

# Test partition is 5% of data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.05)

# Save test split for later evaluation
np.save(os.path.join(DATA_DIR, "x_train.npy"), x_train)
np.save(os.path.join(DATA_DIR, "x_test.npy"),  x_test)
np.save(os.path.join(DATA_DIR, "y_train.npy"), y_train)
np.save(os.path.join(DATA_DIR, "y_test.npy"),  y_test)

# TensorBoard
log_dir = os.path.join('Logs')
tb_callback = TensorBoard(log_dir=log_dir)

# Setting up neural network
# Instantiate model (Sequential API so we can simply add layers)
model = Sequential()

# 3 sets of LSTM layers
# 64 units, returning sequences for next LSTM set, relu activation function, input shape (30 frames and 1662 keypoints per prediction)
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 1662)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu')) # No need to return sequences (next layer is Dense)

# 64 units, relu activation function
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))

# Actions layer
# Returns in the form of [0.7, 0.1, 0.2] where each number is a probability for which action is being made
# In this case, it would be hello, as it is the highest probability of the 3
model.add(Dense(actions.shape[0], activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

model.fit(x_train, y_train, epochs=200, callbacks=[tb_callback]) # Fairly small dataset, so 200 epochs should be enough (more may result in overfitting)

model.save(os.path.join(MODEL_DIR, "sign_model.h5"))
np.save(os.path.join(DATA_DIR, "actions.npy"), actions)

print(model.evaluate(x_test, y_test))