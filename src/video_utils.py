# src/video_utils.py

import os
import cv2
from pathlib import Path

def create_output_dir(output_dir: str):
    """
    Cria o diretório de saída se não existir.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Diretório de saída criado: {output_dir}")

def save_video(frame, output_path, writer=None, fps=25, resolution=(640, 480)):
    """
    Salva um frame em um vídeo ou cria um novo arquivo de vídeo caso ainda não tenha um escritor.
    """
    if writer is None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # codec MP4
        writer = cv2.VideoWriter(output_path, fourcc, fps, resolution)
        print(f"[INFO] Salvando vídeo em: {output_path}")

    writer.write(frame)
    return writer

def show_frame(frame):
    """
    Exibe um frame na tela.
    """
    cv2.imshow("frame", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        return False  # Caso aperte 'q' para sair
    return True
