# yolo-identificando-buracos-em-rodovias
Utilização do algoritmo YOLO para a identificação de buracos em rodovias em tempo real

Detecção de Buracos em Estradas com YOLOv7
Sistema de detecção de buracos em estradas em tempo real utilizando o modelo YOLOv7. O projeto processa imagens e vídeos para identificar e localizar buracos no pavimento, podendo ser aplicado em monitoramento de vias, manutenção preventiva e segurança no trânsito.
Tecnologias utilizadas

Python
YOLOv7 — modelo de detecção de objetos em tempo real
PyTorch — framework de deep learning
OpenCV — processamento de imagens e vídeo

Pré-requisitos

Python 3.8 ou superior
PyTorch
OpenCV

Instale as dependências com:
pip install -r requirements.txt
Pesos do modelo e dataset

Atenção: os pesos treinados e o dataset não estão incluídos neste repositório devido ao seu tamanho (aproximadamente 1 GB).

Para utilizar o projeto, é necessário treinar o modelo do zero. De forma geral, o processo envolve:

Preparar um dataset de imagens de estradas com buracos anotados (formato YOLO).
Configurar o arquivo de dados apontando para as pastas de treino e validação.
Executar o script de treinamento para gerar os pesos do modelo.

Após o treinamento, os pesos gerados poderão ser usados para a detecção.
Como executar

Clone este repositório.
Instale as dependências.
Treine o modelo para gerar os pesos (ver seção anterior).
Execute o script de detecção apontando para a imagem ou vídeo desejado.
