import tensorflow as tf
import numpy as np
import cv2

# --- 1. Carregar o Modelo Salvo ---
try:
    model = tf.keras.models.load_model('modelo_placas.h5')
    print("Modelo 'modelo_placas.h5' carregado com sucesso.")
except Exception as e:
    print(f"Erro ao carregar o modelo: {e}")
    exit()

# --- 2. Definir Nomes das Classes e Limite ---
class_names = ['limite50', 'pare', 'proibidoEstacionar', 'quebraMolas', 'rotatoria']
IMG_WIDTH = 180
IMG_HEIGHT = 180

# !!!!!!!!!   AQUI ESTÁ A MUDANÇA   !!!!!!!!!
# Só vamos aceitar uma resposta se o modelo tiver 
# pelo menos 70% de certeza.
CONFIDENCE_THRESHOLD = 0.70  # (0.70 = 70%)

# --- 3. Iniciar a Captura de Vídeo ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Erro: Não foi possível abrir a webcam.")
    exit()

print("\nWebcam iniciada. Pressione 'q' na janela de vídeo para sair.")

# --- 4. Loop de Processamento ---
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- Preparação da Imagem ---
    img_para_previsao = frame.copy()
    img_para_previsao = cv2.cvtColor(img_para_previsao, cv2.COLOR_BGR2RGB)
    img_para_previsao = cv2.resize(img_para_previsao, (IMG_HEIGHT, IMG_WIDTH))
    
    img_array = tf.keras.utils.img_to_array(img_para_previsao)
    img_array = tf.expand_dims(img_array, 0)

    # --- Fazer a Predição ---
    predicao = model.predict(img_array)
    score = tf.nn.softmax(predicao[0])

    # Pega a confiança (a maior probabilidade)
    confianca = np.max(score)
    # Pega o nome da classe
    classe_predita = class_names[np.argmax(score)]

    # !!!!!!!!!   AQUI ESTÁ A LÓGICA   !!!!!!!!!
    if confianca > CONFIDENCE_THRESHOLD:
        # Se a confiança for ALTA, mostre a previsão
        label = f"{classe_predita} ({confianca * 100:.2f}%)"
        cor = (0, 255, 0) # Verde
    else:
        # Se a confiança for BAIXA, mostre "Nao identificada"
        label = "Nao identificada"
        cor = (0, 0, 255) # Vermelho
    
    # --- Desenhar o Resultado no Frame ---
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, cor, 2)
    cv2.imshow("Reconhecimento de Placas - Pressione 'q' para sair", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 5. Limpeza ---
print("Fechando...")
cap.release()
cv2.destroyAllWindows()