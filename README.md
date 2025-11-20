
Aqui está um arquivo `README.md` que você pode usar para o seu projeto de rastreamento de futebol:

---

# Football Tracking

Este projeto realiza o rastreamento de jogadores em vídeos de futebol utilizando **YOLOv8** para detecção e **ByteTrack** para rastreamento. Ele permite processar múltiplos vídeos, gerar vídeos com trajetórias dos jogadores e exportar os dados em CSV para análise posterior.

## Estrutura do Projeto

```
football-tracking/
├─ data/
│  ├─ input/               # Coloque seus arquivos .mp4 aqui
│  └─ annotations/         # Anotações de Ground Truth (GT) para métricas
├─ outputs/
│  └─ (gerado)             # Vídeo processados
├─ models/
│  └─ yolov8s.pt           # Modelo YOLOv8
├─ trackers/
│  ├─ bytetrack.yaml       # Configuração do ByteTrack
│  ├─ botsort.yaml         # Configuração do BoT-SORT (Modelo p/ comparação)
│  └─ ocsort.yaml          # Configuração do OC-SORT (Modelo p/ comparação)
├─ src/
│  ├─ track_batch.py       # Script para processar múltiplos vídeos
│  ├─ tracking_core.py     # Funções principais de rastreamento e exportação
│  ├─ spaghetti.py         # Funções para desenhar o "rastreador espaguete"
│  └─ utils.py             # Funções auxiliares
├─ requirements.txt        # Dependências do projeto
├─ .env                    # Configurações adicionais (Conf Globais)
├─ .gitignore              # Arquivos para ignorar no Git
└─ README.md            
```

## Como Usar

### Requisitos

1. **Python 3.10+**
2. **CUDA (opcional, para GPUs)**

### Passo 1: Preparar o Ambiente

Clone este repositório e crie um ambiente virtual:

```bash
git clone https://github.com/seu-usuario/football-tracking.git
cd football-tracking
python -m venv .venv
source .venv/bin/activate  # No Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```

### Passo 2: Colocar Vídeos

Coloque os vídeos de futebol (em formatos `.mp4`, `.avi`, `.mov`, etc.) na pasta `data/input/`.

### Passo 3: Processar os Vídeos

Para rodar o rastreamento em todos os vídeos da pasta `data/input/`, basta executar:

```bash
python src/track_batch.py --input_dir data/input --outputs outputs --weights models/yolov8s.pt --tracker trackers/bytetrack.yaml
```

* **--input_dir**: Caminho para a pasta com os vídeos a serem processados.
* **--outputs**: Caminho para a pasta onde os vídeos e os dados serão salvos.
* **--weights**: Caminho para o arquivo de pesos do YOLO (será baixado automaticamente se não estiver presente).
* **--tracker**: Escolha o rastreador (padrão é o **ByteTrack**, mas você pode testar com **BoT-SORT** ou **OC-SORT**).

### Passo 4: Ver os Resultados

Após a execução, os seguintes arquivos serão gerados na pasta `outputs/`:

* **<video>_tracked.mp4**: Vídeo com as caixas de detecção e IDs dos jogadores.
* **<video>_tracks.csv**: CSV com os dados de rastreamento (frame, ID, cx, cy, largura, altura).
* **<video>_spaghetti.mp4**: Vídeo com o "rastreador espaguete", ou seja, as trajetórias dos jogadores.

### Passo 5: (Opcional) Análise de Métricas

Se você tiver anotações de **Ground Truth** (GT), você pode usar ferramentas como **TrackEval** para calcular métricas como IDF1, HOTA e MOTA.

## Personalização

### Mudando o Rastreador

Você pode escolher entre diferentes rastreadores modificando o parâmetro `--tracker`. Por exemplo, se preferir usar o **BoT-SORT** ou **OC-SORT**, altere para:

```bash
--tracker trackers/botsort.yaml
# ou
--tracker trackers/ocsort.yaml
```

### Ajustando o YOLO

Você pode experimentar com diferentes modelos YOLO (como `yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`) para ajustar o desempenho entre velocidade e precisão.

```bash
--weights models/yolov8n.pt
```

### Processando em Lote

Para processar múltiplos vídeos, o script `track_batch.py` foi desenvolvido para percorrer a pasta `data/input/` e gerar os resultados para todos os vídeos automaticamente.

## Estrutura do Código

### `track_batch.py`

Este script é o ponto de entrada para processar múltiplos vídeos. Ele chama as funções de rastreamento e exportação para cada vídeo na pasta de entrada e gera os resultados na pasta de saída.

### `tracking_core.py`

Contém as funções principais, como:

* `track_video()`: Realiza a detecção e rastreamento, salva o vídeo processado e exporta as trilhas em CSV.
* `draw_spaghetti()`: Desenha as trajetórias dos jogadores no vídeo, criando o efeito "espaguete".

### `spaghetti.py`

Este script contém funções específicas para visualização das trajetórias dos jogadores (polylines) ao longo do tempo.

## Dependências

As dependências estão listadas no arquivo `requirements.txt`. Para instalar, basta rodar:

```bash
pip install -r requirements.txt
```

### Dependências Principais:

* **Ultralytics** (para YOLOv8)
* **OpenCV** (para processamento de vídeos)
* **NumPy** e **Pandas** (para manipulação de dados)
* **tqdm** (para exibição de barras de progresso)

## Licença

Este projeto está licenciado sob a [MIT License](LICENSE).

---

Esse `README.md` deve cobrir a instalação, execução e uso do seu projeto de forma clara para qualquer desenvolvedor ou usuário que queira testar ou modificar o sistema de rastreamento. Se precisar de ajustes ou mais detalhes, posso ajudar!
