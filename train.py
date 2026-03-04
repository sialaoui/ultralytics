# train_hybrid_rtdetr.py
from ultralytics import RTDETR

MODEL_YAML = r"ultralytics/cfg/models/custom/yolov8n_yolo_neck_rtdetr_head.yaml"
DATA_YAML  = r"D:\travail\dataset\data.yaml"

def train(data, imgsz=640, epochs=150, batch=56):
    model = RTDETR(MODEL_YAML)

    model.train(
        data=data,
        imgsz=imgsz,
        epochs=epochs,
        patience=25,
        batch=batch,
        device=0,
        workers=4,
        cache=False,
        pretrained=False,
        amp=True,
        optimizer="AdamW",
        lr0=1e-4,
        weight_decay=1e-4,
        warmup_epochs=1.0,
    )
    
if __name__ == "__main__":
    train(DATA_YAML)    