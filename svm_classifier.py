import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

IMG_SIZE = 64

data = []
labels = []

folders = {
    "train/cats":0,
    "train/dogs":1
}

for folder,label in folders.items():

    for file in os.listdir(folder):

        path = os.path.join(folder,file)

        img = cv2.imread(path)

        if img is None:
            continue

        img = cv2.resize(img,(IMG_SIZE,IMG_SIZE))

        img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

        data.append(img.flatten())

        labels.append(label)

X = np.array(data)
y = np.array(labels)

print("Images Loaded:",len(X))

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = SVC(kernel='linear')

model.fit(X_train,y_train)

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test,prediction)

print("Accuracy =",accuracy)

plt.imshow(X_test[0].reshape(64,64),cmap='gray')

if prediction[0]==0:
    plt.title("Predicted : Cat")
else:
    plt.title("Predicted : Dog")

plt.axis("off")
plt.show()