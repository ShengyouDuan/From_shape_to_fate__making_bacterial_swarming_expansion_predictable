from pathlib import Path

import torch
torch.use_deterministic_algorithms(False)
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = True
from ultralytics import YOLO
if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    model = YOLO(str(root / 'ultralytics/cfg/models/Morpher-S/Morpher-S.yaml'))
    model.train(data=str(root / 'data.yaml'),
                imgsz=640,
                epochs=800,
                patience=0,
                save=False,
                single_cls=True,
                batch=16,
                workers=0,
                seed=0,
                amp=False,
                device='cpu'
                )
