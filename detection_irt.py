import torch
import cv2
from pathlib import Path
from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords
from utils.datasets import letterbox
from utils.plots import plot_one_box

# Carregar o modelo YOLOv7
weights = 'epoch_299.pt'  # Caminho para os pesos pré-treinados
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = attempt_load(weights, map_location=device)  # Carregar modelo
model.eval()

# Inicializar a captura de vídeo da câmera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erro ao abrir a câmera!")
    exit()

while True:
    # Ler um frame da câmera
    ret, frame = cap.read()
    if not ret:
        print("Não foi possível capturar o frame da câmera")
        break

    # Pré-processamento do frame
    img = letterbox(frame, new_shape=416)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, HWC to CHW
    img = torch.from_numpy(img.copy()).to(device).float()  # Adicionando .copy() para evitar o erro
    img /= 255.0  # Normalizar para [0, 1]
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    # Inferência
    with torch.no_grad():
        pred = model(img, augment=False)[0]
    
    # Aplicar Non-Max Suppression (NMS)
    pred = non_max_suppression(pred, 0.25, 0.45, classes=None, agnostic=False)

    # Processar as detecções
    for i, det in enumerate(pred):  # Iterar sobre cada detecção
        if len(det):
            # Redimensionar coordenadas para o tamanho original do frame
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], frame.shape).round()

            # Desenhar caixas delimitadoras e labels no frame
            for *xyxy, conf, cls in det:
                label = f'{int(cls)} {conf:.2f}'
                plot_one_box(xyxy, frame, label=label, color=(0, 255, 0), line_thickness=2)

    # Exibir o frame com as detecções
    cv2.imshow("Detecção em Tempo Real com YOLOv7", frame)

    # Pressionar 'q' para sair do loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Liberar a captura e fechar as janelas
cap.release()
cv2.destroyAllWindows()
