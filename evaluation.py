import os
import numpy as np
from sklearn.metrics import multilabel_confusion_matrix, accuracy_score
from tensorflow.keras.models import load_model

MODEL_DIR = "saved_models"
DATA_DIR  = "saved_data"

# Load artifacts
model   = load_model(os.path.join(MODEL_DIR, "sign_model.h5"))
actions = np.load(os.path.join(DATA_DIR, "actions.npy"), allow_pickle=True)
x_train = np.load(os.path.join(DATA_DIR, "x_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
x_test  = np.load(os.path.join(DATA_DIR, "x_test.npy"))
y_test  = np.load(os.path.join(DATA_DIR, "y_test.npy"))

yhat = model.predict(x_train) # Could also try with x_train

ytrue = np.argmax(y_train, axis=1).tolist() # Could also try with y_train
yhat = np.argmax(yhat, axis=1).tolist()

# 2x2 confusion matrix to evaluate model based on number of true negative, false negative, true positive, and false positive detections
# The matrix format is as follows:
#       [[True Negative, False Positive],
#        [False Negative, True Positive]]
print("Matrices: \n", multilabel_confusion_matrix(ytrue, yhat))

print("Accuracy: ", accuracy_score(ytrue, yhat))