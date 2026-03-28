# test.py
import os
import cv2
import torch
import numpy as np
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import matplotlib.pyplot as plt

def load_model(checkpoint_path, device="cpu"):
    model = fasterrcnn_resnet50_fpn_v2()
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval().to(device)
    return model

def read_dicom_image(dicom_path):
    dicom = pydicom.dcmread(dicom_path)
    img = apply_voi_lut(dicom.pixel_array, dicom)
    if dicom.PhotometricInterpretation == "MONOCHROME1":
        img = np.amax(img) - img
    img = (img - img.min()) / (img.max() - img.min() + 1e-6)
    img = (img * 255).astype(np.uint8)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img_rgb

def predict(model, image, device="cpu", threshold=0.5):
    # 转为 Tensor [C, H, W]，值域 [0, 1]
    img_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    with torch.no_grad():
        prediction = model([img_tensor.to(device)])[0]
    
    boxes = prediction["boxes"].cpu().numpy()
    scores = prediction["scores"].cpu().numpy()
    labels = prediction["labels"].cpu().numpy()

    # 过滤低置信度
    keep = scores >= threshold
    return {
        "boxes": boxes[keep],
        "scores": scores[keep],
        "labels": labels[keep]
    }

def draw_boxes(image, result, save_path=None):
    img_draw = image.copy()
    for box, score in zip(result["boxes"], result["scores"]):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(img_draw, f"{score:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    if save_path:
        cv2.imwrite(save_path, cv2.cvtColor(img_draw, cv2.COLOR_RGB2BGR))
        print(f"✅ 结果已保存至: {save_path}")
    else:
        plt.figure(figsize=(10, 10))
        plt.imshow(img_draw)
        plt.axis("off")
        plt.show()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dicom", type=str, required=True, help="输入 DICOM 文件路径")
    parser.add_argument("--model", type=str, default="models/fastercnn_pneumonia_best.pth")
    parser.add_argument("--output", type=str, default="test_output.jpg", help="输出图像路径")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # 1. 加载模型
    model = load_model(args.model, device)

    # 2. 读取图像
    image = read_dicom_image(args.dicom)

    # 3. 推理
    result = predict(model, image, device, args.threshold)

    print(f"检测到 {len(result['boxes'])} 个病灶区域")
    for i, (box, score) in enumerate(zip(result["boxes"], result["scores"])):
        print(f"  病灶 {i+1}: bbox={box.astype(int)}, 置信度={score:.3f}")

    # 4. 可视化并保存
    draw_boxes(image, result, save_path=args.output)