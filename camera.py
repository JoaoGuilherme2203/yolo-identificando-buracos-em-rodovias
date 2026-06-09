import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erro ao abrir a câmera.")
else:
    print("Câmera aberta com sucesso.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Erro ao capturar o frame.")
        break
    
    cv2.imshow("Camera", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        cv2.imwrite("FotoCapturada.jpg", frame)
        break

cap.release()
cv2.destroyAllWindows()