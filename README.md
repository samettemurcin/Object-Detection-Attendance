cat > README.md << 'EOF'
# Object Detection Attendance System

Privacy-focused attendance system that identifies students by their personal objects — no facial recognition.

## Results
- mAP@0.5: 95.2%
- Recall: 92.3%
- ResNet18 classification accuracy: 99.84%

## Tech Stack
Python · YOLOv8 · PyTorch · OpenCV · Gradio

## How It Works
1. Each student uploads 100+ photos of their unique object
2. Auto-annotation using OpenCV contour detection + GrabCut
3. Synthetic grid images (2×2 to 5×5) generated for training
4. YOLOv8s trained on 39 custom classes
5. Live detection via Gradio web app

## Team
Zhengxin Chen · Yi Liu · Samet Temurcin · Greta Wang
Northeastern University — IE 7615: Deep Learning for AI
EOF

git add README.md
git commit -m "add README"
git push
