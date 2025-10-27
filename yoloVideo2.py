from ultralytics import YOLO
import cv2
import requests
import tempfile

# Cargar modelo YOLOv11 preentrenado (nano: rápido / small: más preciso)
model = YOLO("yolo11m.pt")

# URL del video (puedes cambiarla por otra)

#video_url = "https://cdn.pixabay.com/video/2023/07/07/170466-843561657_large.mp4" #trafico y personas, semaforo

#video_url = "https://cdn.pixabay.com/video/2024/06/04/215258_large.mp4" #solo trafico de carros

#video_url = "https://cdn.pixabay.com/video/2019/08/06/25816-352978422_large.mp4" #trafico y personas

video_url = "https://cdn.pixabay.com/video/2021/08/18/85465-589196055_large.mp4" #persona, gato, laptop

#  Descargar el video temporalmente
print("Descargando video...")
response = requests.get(video_url, stream=True)
with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmpfile:
    for chunk in response.iter_content(chunk_size=8192):
        if chunk:
            tmpfile.write(chunk)
    video_path = tmpfile.name

print(f"Video descargado en: {video_path}")

# Abrir el video con OpenCV
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("❌ Error al abrir el video.")
    exit()

print("\nPresiona 'q' para detener el video.\n")

# === ⚙️ Configuración de redimensionado ===
# Cambia estos valores según tu preferencia o resolución de pantalla
new_width = 800     # Ancho del video
new_height = 450    # Alto del video

# Procesar cada frame del video
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔹 Redimensionar el frame antes de procesarlo
    frame_resized = cv2.resize(frame, (new_width, new_height))

    # 🔹 Ejecutar detección en el frame redimensionado
    results = model.predict(frame_resized, imgsz=640, conf=0.5, verbose=False)

    # 🔹 Dibujar resultados en el frame
    annotated_frame = results[0].plot()

    # 🔹 Contar personas y vehículos detectados
    boxes = results[0].boxes
    people = 0
    vehicles = 0

    for box in boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id].lower()
        if label == "person":
            people += 1
        elif label in ["car", "bus", "truck", "motorbike", "bicycle"]:
            vehicles += 1

    # 🔹 Mostrar conteo en pantalla
    cv2.putText(annotated_frame, f"Personas: {people}  Vehiculos: {vehicles}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # 🔹 Mostrar video en ventana
    cv2.imshow("Detección YOLOv11", annotated_frame)

    # 🔹 Salir con la tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Liberar recursos
cap.release()
cv2.destroyAllWindows()

print("\n✅ Detección finalizada correctamente.")