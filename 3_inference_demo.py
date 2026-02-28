"""
Discriminative Project Milestone #2 - Part 3
Inference: Given image of multiple objects, output IDs and locations
"""
import cv2
from pathlib import Path
from ultralytics import YOLO

def run_inference(image_path, model_path="runs/detect/milestone2_train/weights/best.pt"):
    """Run inference and return IDs + locations"""
    model = YOLO(model_path)
    results = model(image_path, conf=0.25, iou=0.5)
    
    detections = []
    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = model.names[cls_id]
                detections.append({
                    "id": cls_id,
                    "name": class_name,
                    "bbox": (x1, y1, x2, y2),
                    "confidence": conf
                })
    return detections, results

def visualize_and_save(image_path, output_path="output_detection.jpg"):
    """Run inference and save visualized result"""
    detections, results = run_inference(image_path)
    
    img = cv2.imread(image_path)
    if img is None:
        print("Could not load image")
        return None
    
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det["bbox"]
        color = colors[i % len(colors)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"ID:{det['id']} {det['name']} {det['confidence']:.2f}"
        cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    cv2.imwrite(output_path, img)
    print(f"Saved visualization to {output_path}")
    return detections, img

if __name__ == "__main__":
    # Use first test image
    test_img = Path("dataset/images/test").glob("*.jpg")
    first = next(test_img, None)
    if first:
        dets, _ = visualize_and_save(str(first), "inference_result.jpg")
        print("\nDetected objects (IDs and locations):")
        for d in dets:
            print(f"  ID {d['id']} ({d['name']}): bbox={d['bbox']}, conf={d['confidence']:.2f}")
    else:
        print("No test images found. Run 1_generate_dataset.py first.")
