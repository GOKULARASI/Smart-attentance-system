import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
import requests
import json

# API URL
url = 'http://localhost:8080/mark/markpresent'

# Create a file with today's date
time_now_temp = datetime.now()
file_name = time_now_temp.strftime('%d_%m_%Y.csv')
test = open(file_name, 'a+')


# Path to student images
path = r"C:\Users\Lenovo\OneDrive\Desktop\Smart-Attendance-System-main\Face Recognition\images"
images = []
personNames = []
s_details = []

# Load images and extract student details
myList = os.listdir(path)
for cu_img in myList:
    current_Img = cv2.imread(f'{path}/{cu_img}')
    images.append(current_Img)
    personNames.append(os.path.splitext(cu_img)[0])

# Split file names into roll, name, branch
for i in range(len(personNames)):
    x = personNames[i].split("_")   # Example: "101_Gokularasi_CSE"
    s_details.append(x)


# Function to encode known faces
def faceEncodings(images):
    print("Encoding started pls wait 30sec")
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(img)
        if len(encodings) > 0:   # avoid index error if no face
            encodeList.append(encodings[0])
    return encodeList


# Function to mark attendance
def attendance(roll, name, branch):
    with open(file_name, 'r+') as f:
        myDataList = f.readlines()
        nameList = []
        for line in myDataList:
            entry = line.split(',')
            nameList.append(entry[0])
        if name not in nameList:
            time_now = datetime.now()
            tStr = time_now.strftime('%H:%M:%S')
            dStr = time_now.strftime('%Y-%m-%d')
            d1 = {
                "rollno": roll,
                "name": name,
                "branch": branch,
                "time": tStr,
                "date": dStr
            }
            # Send data to server
            try:
                r = requests.post(url, json=d1)
                print("Status:", r.text)
            except Exception as e:
                print("[Error] Could not send to API:", e)

            # Save to CSV
            f.writelines(f'\n{name}, Roll: {roll}, Branch: {branch}, Time: {tStr}, Date: {dStr}')


# Encode known faces
encodeListKnown = faceEncodings(images)

print('All Encodings Complete!!!')
print("Starting camera")

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    faces = cv2.resize(frame, (0, 0), None, 0.5, 0.5)
    faces = cv2.cvtColor(faces, cv2.COLOR_BGR2RGB)

    facesCurrentFrame = face_recognition.face_locations(faces)
    encodesCurrentFrame = face_recognition.face_encodings(faces, facesCurrentFrame)

    for encodeFace, faceLoc in zip(encodesCurrentFrame, facesCurrentFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        matchIndex = np.argmin(faceDis)

        # Set threshold (tune if needed, 0.5–0.6 works best)
        if faceDis[matchIndex] < 0.5:
            roll = s_details[matchIndex][0]
            name = s_details[matchIndex][1].upper()

            if matchIndex < len(s_details) and len(s_details[matchIndex]) > 2:
                branch = s_details[matchIndex][2].upper()
            else:
                print("[Warning] No valid student details found for this match.")
                continue

            # Draw rectangle and name on face
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 2, x2 * 2, y2 * 2, x1 * 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(frame, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, name, (x1 + 6, y2 - 6),
                        cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

            attendance(roll, name, branch)

        else:
            # Unknown person
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 2, x2 * 2, y2 * 2, x1 * 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.rectangle(frame, (x1, y2 - 35), (x2, y2), (0, 0, 255), cv2.FILLED)
            cv2.putText(frame, "Unknown", (x1 + 6, y2 - 6),
                        cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
            print("[INFO] Unknown person detected!")

    cv2.imshow('Webcam', frame)
    if cv2.waitKey(1) == 13:  # Enter key to exit
        break

cap.release()
cv2.destroyAllWindows()