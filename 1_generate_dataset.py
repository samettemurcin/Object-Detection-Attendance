"""
Discriminative Project Milestone #2 - Part 1
Dataset Generation: Create 100+ images by concatenating single-object images
"""
import os
import random
import numpy as np
from pathlib import Path

# Use PIL if available, else fallback (PIL usually pre-installed)
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    try:
        import cv2
        HAS_CV2 = True
    except ImportError:
        HAS_CV2 = False

# Configuration
SINGLE_OBJECT_DIR = "single_objects"  # Put your single-object images here
OUTPUT_DIR = "dataset"
TRAIN_IMAGES = 80
TEST_IMAGES = 25
MIN_OBJECTS = 2
MAX_OBJECTS = 4
CANVAS_SIZE = (640, 640)
AUGMENT = True  # Data augmentation

def create_sample_images():
    """Create sample single-object images if folder is empty (for demo)"""
    sample_dir = Path(SINGLE_OBJECT_DIR)
    sample_dir.mkdir(parents=True, exist_ok=True)
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    for i, color in enumerate(colors):
        arr = np.zeros((150, 150, 3), dtype=np.uint8)
        arr[:] = color
        arr[10:141, 10] = arr[10:141, 140] = arr[10, 10:141] = arr[140, 10:141] = 255
        img = Image.fromarray(arr)
        img.save(sample_dir / f"object_{i}.png")
    print(f"Created {len(colors)} sample single-object images in {SINGLE_OBJECT_DIR}")

def load_single_objects():
    """Load all single-object images"""
    obj_dir = Path(SINGLE_OBJECT_DIR)
    if not obj_dir.exists():
        create_sample_images()
    images = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        for f in obj_dir.glob(ext):
            img = Image.open(f).convert("RGB")
            images.append((str(f.stem), np.array(img)))
    return images

def augment_image(img):
    """Apply data augmentation"""
    if not AUGMENT or random.random() > 0.5:
        return img
    if random.random() > 0.5:
        img = np.fliplr(img)
    bright = random.uniform(0.8, 1.2)
    img = np.clip(img.astype(float) * bright, 0, 255).astype(np.uint8)
    return img

def concatenate_images(object_images, object_ids):
    """Create composite image and YOLO format annotations"""
    canvas = np.ones((CANVAS_SIZE[1], CANVAS_SIZE[0], 3), dtype=np.uint8) * 255
    annotations = []
    used_positions = []
    for obj_img, obj_id in zip(object_images, object_ids):
        obj_img = augment_image(obj_img.copy())
        h, w = obj_img.shape[:2]
        max_size = 200
        scale = min(max_size / max(h, w), 1.0)
        new_w, new_h = int(w * scale), int(h * scale)
        pil_img = Image.fromarray(obj_img).resize((new_w, new_h))
        obj_img = np.array(pil_img)
        for _ in range(50):
            x = random.randint(20, CANVAS_SIZE[0] - new_w - 20)
            y = random.randint(20, CANVAS_SIZE[1] - new_h - 20)
            overlap = False
            for (px, py, pw, ph) in used_positions:
                if not (x + new_w < px or x > px + pw or y + new_h < py or y > py + ph):
                    overlap = True
                    break
            if not overlap:
                canvas[y:y+new_h, x:x+new_w] = obj_img
                x_center = (x + new_w/2) / CANVAS_SIZE[0]
                y_center = (y + new_h/2) / CANVAS_SIZE[1]
                norm_w = new_w / CANVAS_SIZE[0]
                norm_h = new_h / CANVAS_SIZE[1]
                annotations.append((obj_id, x_center, y_center, norm_w, norm_h))
                used_positions.append((x, y, new_w, new_h))
                break
    return canvas, annotations

def main():
    os.makedirs(f"{OUTPUT_DIR}/images/train", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/images/test", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/labels/train", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/labels/test", exist_ok=True)
    
    objects = load_single_objects()
    if not objects:
        print("ERROR: No single-object images found. Add images to", SINGLE_OBJECT_DIR)
        return
    
    class_names = list(set([o[0] for o in objects]))
    class_to_id = {name: i for i, name in enumerate(sorted(class_names))}
    
    total = TRAIN_IMAGES + TEST_IMAGES
    print(f"Generating {total} images ({TRAIN_IMAGES} train, {TEST_IMAGES} test)...")
    
    for idx in range(total):
        split = "train" if idx < TRAIN_IMAGES else "test"
        n_objects = random.randint(MIN_OBJECTS, MAX_OBJECTS)
        selected = random.choices(objects, k=n_objects)
        obj_imgs = [s[1] for s in selected]
        obj_ids = [class_to_id[s[0]] for s in selected]
        
        canvas, annotations = concatenate_images(obj_imgs, obj_ids)
        
        img_path = f"{OUTPUT_DIR}/images/{split}/img_{idx:04d}.jpg"
        label_path = f"{OUTPUT_DIR}/labels/{split}/img_{idx:04d}.txt"
        
        Image.fromarray(canvas).save(img_path)
        with open(label_path, 'w') as f:
            for ann in annotations:
                f.write(f"{ann[0]} {ann[1]:.6f} {ann[2]:.6f} {ann[3]:.6f} {ann[4]:.6f}\n")
    
    # Create data.yaml for YOLO
    with open(f"{OUTPUT_DIR}/data.yaml", 'w') as f:
        f.write(f"path: {os.path.abspath(OUTPUT_DIR)}\n")
        f.write("train: images/train\n")
        f.write("val: images/test\n")
        f.write(f"nc: {len(class_names)}\n")
        f.write(f"names: {sorted(class_names)}\n")
    
    print(f"Done! Generated {total} images.")
    print(f"Classes: {sorted(class_names)}")
    print(f"Dataset saved to {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
