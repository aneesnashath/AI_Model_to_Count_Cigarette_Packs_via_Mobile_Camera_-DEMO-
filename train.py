"""
Train a YOLOv8 model on the custom cigarette pack dataset.
Usage:
    python train.py
This script downloads a pre-trained YOLOv8n model and fine‑tunes it on your local dataset defined in
``datasets/cigarette_pack/data.yaml``. After training, the resulting weights are saved into the
``runs/detect/train/weights`` directory. You can adjust the number of epochs, image size,
and other hyperparameters below.
"""
from ultralytics import YOLO

def main():
    # Load a pre-trained model (YOLOv8n)
    model = YOLO('yolov8n.pt')
    # Train the model on the custom dataset
    model.train(
        data='datasets/cigarette_pack/data.yaml',
        epochs=1,
        imgsz=640,
        batch=1,
        device='cpu',
        pretrained=True,
        name='cigarette_pack_demo'
    )

if __name__ == '__main__':
    main()
