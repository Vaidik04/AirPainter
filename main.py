# Advanced Air Painter (SkyCanvas) using OpenCV and MediaPipe + Voice + Gesture + Shape Detection + More

import cv2
import numpy as np
import mediapipe as mp
import time
import pyttsx3
import speech_recognition as sr
import random

# Text-to-Speech setup
engine = pyttsx3.init()
def speak(text):
    engine.say(text)
    engine.runAndWait()

# Voice command recognizer
recognizer = sr.Recognizer()
def listen():
    with sr.Microphone() as source:
        print("Listening for voice command...")
        audio = recognizer.listen(source, phrase_time_limit=2)
        try:
            command = recognizer.recognize_google(audio).lower()
            print("Recognized Command:", command)
            return command
        except:
            print("Could not recognize voice command.")
            return ""

# Mediapipe Hand Detection Setup
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1)
mpDraw = mp.solutions.drawing_utils

# Color Palette with gradient toggle
colors = [(255, 0, 255), (255, 0, 0), (0, 255, 0), (0, 255, 255), (0, 0, 0)]
colorIndex = 0
gradientMode = False

drawColor = colors[colorIndex]
brushThickness = 10
eraserThickness = 50
imgCanvas = np.zeros((720, 1280, 3), np.uint8)
xp, yp = 0, 0
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

def fingersUp(lmList):
    fingers = []
    tipIds = [4, 8, 12, 16, 20]
    if lmList[tipIds[0]][1] > lmList[tipIds[0]-1][1]: fingers.append(1)
    else: fingers.append(0)
    for id in range(1, 5):
        if lmList[tipIds[id]][2] < lmList[tipIds[id]-2][2]: fingers.append(1)
        else: fingers.append(0)
    return fingers

# Undo stack
drawStack = []

# Shape drawing mode
shapeMode = False
startShape = None
shapeType = "rectangle"  # default

# Multicolor Gradient generator
def getRandomColor():
    return (random.randint(100, 255), random.randint(100, 255), random.randint(100, 255))

def drawBrush(img, x1, y1, xp, yp):
    global drawColor
    if gradientMode:
        color = getRandomColor()
    else:
        color = drawColor

    if color == (0, 0, 0):
        cv2.line(img, (xp, yp), (x1, y1), color, eraserThickness)
        cv2.line(imgCanvas, (xp, yp), (x1, y1), color, eraserThickness)
    else:
        cv2.line(img, (xp, yp), (x1, y1), color, brushThickness)
        cv2.line(imgCanvas, (xp, yp), (x1, y1), color, brushThickness)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lmList = []
            for id, lm in enumerate(handLms.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy])
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

            if lmList:
                x1, y1 = lmList[8][1:]  # Index tip
                x2, y2 = lmList[12][1:] # Middle tip
                fingers = fingersUp(lmList)

                if fingers[1] and fingers[2]:
                    xp, yp = 0, 0
                    cv2.rectangle(img, (x1-25, y1-25), (x2+25, y2+25), drawColor, cv2.FILLED)
                    if y1 < 100:
                        colorIndex = x1 // 250
                        drawColor = colors[colorIndex % len(colors)]

                elif fingers[1] and not fingers[2]:
                    if shapeMode:
                        if not startShape:
                            startShape = (x1, y1)
                        else:
                            imgCanvasCopy = imgCanvas.copy()
                            if shapeType == "rectangle":
                                cv2.rectangle(imgCanvasCopy, startShape, (x1, y1), drawColor, brushThickness)
                            elif shapeType == "circle":
                                radius = int(np.hypot(x1 - startShape[0], y1 - startShape[1]))
                                cv2.circle(imgCanvasCopy, startShape, radius, drawColor, brushThickness)
                            img = cv2.bitwise_or(img, imgCanvasCopy)
                    else:
                        cv2.circle(img, (x1, y1), 15, drawColor, cv2.FILLED)
                        if xp == 0 and yp == 0:
                            xp, yp = x1, y1
                        drawBrush(img, x1, y1, xp, yp)
                        xp, yp = x1, y1

                if fingers[1] and fingers[2] and not fingers[3] and not fingers[4]:
                    if drawStack:
                        imgCanvas = drawStack.pop()

    if xp != 0 and yp != 0:
        drawStack.append(imgCanvas.copy())

    imgGray = cv2.cvtColor(imgCanvas, cv2.COLOR_BGR2GRAY)
    _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV)
    imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)
    img = cv2.bitwise_and(img, imgInv)
    img = cv2.bitwise_or(img, imgCanvas)

    for i in range(len(colors)):
        cv2.rectangle(img, (i*250, 0), ((i+1)*250, 100), colors[i], cv2.FILLED)
        if i == colorIndex:
            cv2.rectangle(img, (i*250, 0), ((i+1)*250, 100), (255, 255, 255), 5)

    # Display gradient mode toggle
    cv2.putText(img, f"Gradient: {'On' if gradientMode else 'Off'}", (10, 710), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 255), 2)

    cv2.imshow("SkyCanvas - Air Painter", img)
    key = cv2.waitKey(1)

    if key == ord('s'):
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        cv2.imwrite(f"SkyCanvas_{timestamp}.png", imgCanvas)
        speak("Canvas saved")
    elif key == ord('v'):
        command = listen()
        if "rectangle" in command:
            shapeType = "rectangle"
            shapeMode = True
            startShape = None
            speak("Rectangle shape mode")
        elif "circle" in command:
            shapeType = "circle"
            shapeMode = True
            startShape = None
            speak("Circle shape mode")
        elif "free" in command:
            shapeMode = False
            speak("Free draw mode")
        elif "clear" in command:
            imgCanvas = np.zeros((720, 1280, 3), np.uint8)
            speak("Canvas cleared")
        elif "undo" in command:
            if drawStack:
                imgCanvas = drawStack.pop()
                speak("Undo")
        elif "gradient" in command:
            gradientMode = not gradientMode
            speak("Gradient mode on" if gradientMode else "Gradient mode off")
    elif key == ord('g'):
        gradientMode = not gradientMode
        speak("Gradient mode on" if gradientMode else "Gradient mode off")
    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()
