# 1. Instalar librería oficial
# pip install ultralytics==8.3.0

# 2. Importar librería
from ultralytics import YOLO
from PIL import Image
import requests

# 3. Descargar modelo preentrenado (versión "small" o "nano" para velocidad)
model = YOLO("yolo11n.pt") 

# 4. Cargar imagen
#url = "https://brujula.com.gt/wp-content/uploads/2017/06/transmetro.jpg"

image_path = r"C:\Users\andmg\MegaSync\MAESTRIA\INTELIGENCIA ARTIFICIAL\openAI\Transmetro-de-Guatemala.jpg"

#image = Image.open(requests.get(url, stream=True).raw)

image = Image.open(image_path)

# 5. Ejecutar detección
results = model(image, imgsz=1280)

# 6. Mostrar resultados
results[0].show()

# Mostrar detecciones en consola
print("\n=== Objetos detectados ===")
for box in results[0].boxes:
    cls_id = int(box.cls[0])
    label = model.names[cls_id]
    conf = float(box.conf[0])
    print(f"{label}: {conf:.2f}")