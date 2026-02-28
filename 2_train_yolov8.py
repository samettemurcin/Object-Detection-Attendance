"""
Discriminative Project Milestone #2 - Part 2
Custom train YOLOv8 for object detection
"""
from ultralytics import YOLO

def train():
    model = YOLO("yolov8n.pt")  # Start from pretrained
    
    results = model.train(
        data="dataset/data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        project="runs/detect",
        name="milestone2_train",
        exist_ok=True,
        verbose=True
    )
    print("Training complete! Best model saved to runs/detect/milestone2_train/weights/best.pt")
    return results

if __name__ == "__main__":
    train()
