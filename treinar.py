import tensorflow as tf
import matplotlib.pyplot as plt
import os

# --- 1. Definir Caminhos e Variáveis ---
# ATENÇÃO AQUI: Verifique se sua estrutura é /train/imagens/ ou só /train/
# Baseado na sua captura de tela, os caminhos corretos são:
base_dir = 'placas_database'
train_dir = os.path.join(base_dir, 'train', 'imagens')
validation_dir = os.path.join(base_dir, 'val', 'imagens')

# Parâmetros para o pré-processamento
IMG_WIDTH = 180
IMG_HEIGHT = 180
BATCH_SIZE = 32 # Quantas imagens o modelo vê de uma vez

# --- 2. Carregar os Dados ---
# Esta função é a mágica do Keras. 
# Ela lê as pastas e automaticamente entende as classes (limite50, pare, etc.)
print("Carregando dataset de treino...")
train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    seed=123,           # Semente para garantir que o embaralhamento seja o mesmo
    shuffle=True,       # Embaralhar os dados de treino (essencial)
    image_size=(IMG_HEIGHT, IMG_WIDTH), # Redimensiona todas as imagens
    batch_size=BATCH_SIZE
)

print("Carregando dataset de validação...")
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    validation_dir,
    seed=123,
    shuffle=False,      # Não precisa embaralhar os dados de validação
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE
)

# --- 3. Verificar se Funcionou ---
# Vamos pegar os nomes das classes que o Keras encontrou (os nomes das suas pastas)
class_names = train_dataset.class_names
print("Classes encontradas:", class_names)

# Vamos criar uma "grade" de 3x3 e mostrar 9 imagens
plt.figure(figsize=(10, 10))

# Pega o primeiro "lote" (batch) de imagens do dataset de treino
for images, labels in train_dataset.take(1):
  for i in range(9):
    if i >= len(images): # Adiciona verificação para lotes menores que 9
        break
    ax = plt.subplot(3, 3, i + 1)
    # Mostra a imagem
    plt.imshow(images[i].numpy().astype("uint8"))
    # Coloca o nome da classe como título
    plt.title(class_names[labels[i]])
    plt.axis("off")

# Mostra a janela com as imagens
print("Mostrando imagens de exemplo. Feche a janela para continuar.")
plt.show()

print("\n--- Carregamento de dados concluído. Iniciando otimização... ---")


# --- 4. Otimizar o Desempenho ---
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# --- 5. Definir a Arquitetura do Modelo (A "IA") ---
num_classes = len(class_names) # Pega o número de classes (ex: 5)

model = tf.keras.models.Sequential([
    # Adiciona "Data Augmentation" para variar as imagens (melhora o treino)
    tf.keras.layers.RandomFlip("horizontal", input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    
    # Camada de normalização (pixels de 0-255 para 0-1)
    tf.keras.layers.Rescaling(1./255),
    
    # Camadas de Convolução (o "olho" da IA)
    tf.keras.layers.Conv2D(16, 3, padding='same', activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    
    # Camada de "achatamento" para preparar para a decisão final
    tf.keras.layers.Flatten(),
    
    # Camada de decisão
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(num_classes) # Saída com o número de classes
])

# --- 6. Compilar o Modelo ---
# Diz ao modelo como ele deve aprender
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

print("\n--- Arquitetura do Modelo ---")
model.summary() # Mostra um resumo do modelo

# --- 7. Treinar o Modelo ---
print("\n--- Iniciando o Treinamento ---")
# Defina quantas "épocas" (voltas) o modelo vai treinar
epochs = 10 

history = model.fit(
  train_dataset,
  validation_data=validation_dataset,
  epochs=epochs
)

# --- 8. Salvar o Modelo Treinado (O "Cérebro") ---
# Este é o arquivo que você usará na Fase 2!
model.save('modelo_placas.h5')

print(f"\n--- Treinamento Concluído! Modelo salvo como 'modelo_placas.h5' ---")