import cv2
import numpy as np
import tensorflow as tf
import time

# === Cargar modelo TFLite ===
interpreter = tf.lite.Interpreter(model_path="model_eye.tflite")  # tu modelo exportado
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

IMG = 24   # tamaño del modelo

def preprocess(frame, roi):
    x, y, w, h = roi
    eye = frame[y:y+h, x:x+w]          # recortar ROI
    eye = cv2.resize(eye, (IMG, IMG))  # escalar
    eye = eye.astype(np.float32) / 255.0
    eye = np.expand_dims(eye, axis=(0, -1))  # [1,24,24,1]
    return eye

def predict_eye(eye_img):
    interpreter.set_tensor(input_details[0]['index'], eye_img)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0]
    return float(output[1])  # pClosed

# === Abrir webcam ===
cap = cv2.VideoCapture(0)  # 0 = cámara interna
if not cap.isOpened():
    print("No se pudo abrir la cámara")
    exit()

# Ventana deslizante para PERCLOS
perclos_acc = 0
perclos_cnt = 0
window_frames = 150   # ~15s si 10 fps
alarm_th = 0.40

# ROIs fijos (ajusta a tu cara en laptop)
leftEyeROI = (100, 100, 60, 40)
rightEyeROI = (220, 100, 60, 40)

print("Presiona 'q' para salir...")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Extraer ojos
    inL = preprocess(gray, leftEyeROI)
    inR = preprocess(gray, rightEyeROI)

    pClosedL = predict_eye(inL)
    pClosedR = predict_eye(inR)
    pClosed = 0.5 * (pClosedL + pClosedR)

    # PERCLOS
    perclos_acc += 1.0 if pClosed > 0.5 else 0.0
    perclos_cnt += 1
    if perclos_cnt >= window_frames:
        perclos = perclos_acc / perclos_cnt
        print(f"pClosed={pClosed:.2f}, PERCLOS={perclos:.2f}")
        if perclos > alarm_th:
            print("⚠️ Somnolencia detectada ⚠️")
        perclos_acc = 0
        perclos_cnt = 0

    # Dibujar ROIs
    cv2.rectangle(frame, (leftEyeROI[0], leftEyeROI[1]),
                  (leftEyeROI[0]+leftEyeROI[2], leftEyeROI[1]+leftEyeROI[3]), (0,255,0), 2)
    cv2.rectangle(frame, (rightEyeROI[0], rightEyeROI[1]),
                  (rightEyeROI[0]+rightEyeROI[2], rightEyeROI[1]+rightEyeROI[3]), (0,255,0), 2)

    cv2.putText(frame, f"pClosed: {pClosed:.2f}", (30, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    cv2.imshow("Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
