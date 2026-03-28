# batch_test.py
import os
import cv2
import torch
import numpy as np
import pydicom
import json
from pathlib import Path
from pydicom.pixel_data_handlers.util import apply_voi_lut
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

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
    img_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    with torch.no_grad():
        prediction = model([img_tensor.to(device)])[0]
    
    boxes = prediction["boxes"].cpu().numpy()
    scores = prediction["scores"].cpu().numpy()
    labels = prediction["labels"].cpu().numpy()

    keep = scores >= threshold
    return {
        "boxes": boxes[keep].tolist(),
        "scores": scores[keep].tolist(),
        "labels": labels[keep].tolist()
    }

def draw_and_save(image, result, output_path):
    img_draw = image.copy()
    for box, score in zip(result["boxes"], result["scores"]):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(img_draw, f"{score:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    # OpenCV 默认 BGR，但我们的图像是 RGB
    bgr_img = cv2.cvtColor(img_draw, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, bgr_img)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="test_images", help="包含 .dcm 文件的目录")
    parser.add_argument("--output_dir", type=str, default="test_outputs", help="输出结果目录")
    parser.add_argument("--model", type=str, default="models/fastercnn_pneumonia_best.pth")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    # 设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # 加载模型
    model = load_model(args.model, device)
    print(f"✅ 模型已加载: {args.model}")

    # 获取所有 DICOM 文件
    input_dir = Path(args.input_dir)
    dcm_files = list(input_dir.glob("*.dcm"))
    if not dcm_files:
        print(f"❌ 在 {input_dir} 中未找到任何 .dcm 文件！")
        return

    print(f"🔍 发现 {len(dcm_files)} 个 DICOM 文件，开始批量推理...")

    all_results = {}

    for i, dcm_path in enumerate(dcm_files, 1):
        patient_id = dcm_path.stem  # 文件名（不含扩展名）
        print(f"[{i}/{len(dcm_files)}] 处理: {patient_id}")

        try:
            # 读取图像
            image = read_dicom_image(str(dcm_path))
            
            # 推理
            result = predict(model, image, device, args.threshold)
            
            # 保存可视化结果
            output_img_path = output_dir / f"{patient_id}_result.jpg"
            draw_and_save(image, result, str(output_img_path))
            
            # 记录结果
            all_results[patient_id] = {
                "num_lesions": len(result["boxes"]),
                "bboxes": result["boxes"],
                "scores": result["scores"]
            }

        except Exception as e:
            print(f"  ❌ 处理 {patient_id} 时出错: {e}")
            all_results[patient_id] = {"error": str(e)}

    # 保存汇总 JSON
    json_path = output_dir / "batch_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n🎉 批量测试完成！")
    print(f"   - 输出图像: {output_dir}/*.jpg")
    print(f"   - 汇总结果: {json_path}")

if __name__ == "__main__":
    main()