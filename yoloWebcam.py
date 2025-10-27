from ultralytics import YOLO
import cv2

# Cargar modelo
model = YOLO("yolo11n.pt")

# Abrir cámara (0 = cámara principal)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detección de objetos en cada frame
    results = model(frame)

    # Mostrar el resultado en una ventana
    annotated_frame = results[0].plot()
    cv2.imshow("Detección en tiempo real (YOLOv11)", annotated_frame)

    # Salir con tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
