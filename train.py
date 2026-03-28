import os
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import DataLoader, random_split
from dataset import RSNADataset
import argparse
import time
from collections import defaultdict
def collate_fn(batch):
    return tuple(zip(*batch))
# ----------------------------
# 配置参数
# ----------------------------
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_csv", type=str, default="data/stage_2_train_labels.csv")
    parser.add_argument("--dicom_dir", type=str, default="data/stage_2_train_images")
    parser.add_argument("--output_dir", type=str, default="models")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=2)  # 小 batch 适应显存
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max_images", type=int, default=2000)  # 新增：最大图像数量
    return parser.parse_args()

# ----------------------------
# 训练一个 epoch
# ----------------------------
def train_one_epoch(model, optimizer, data_loader, device, epoch):
    model.train()
    total_loss = 0
    start_time = time.time()
    for batch_idx, (images, targets) in enumerate(data_loader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()
        if batch_idx % 10 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx}, Loss: {losses.item():.4f}")

    avg_loss = total_loss / len(data_loader)
    print(f"Epoch {epoch} finished. Avg Loss: {avg_loss:.4f}, Time: {time.time() - start_time:.1f}s")
    return avg_loss

# ----------------------------
# 主函数
# ----------------------------
def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # 创建数据集
    full_dataset = RSNADataset(args.data_csv, args.dicom_dir)
    limited_indices = full_dataset.image_ids[:args.max_images]
    full_dataset.image_ids = limited_indices
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2
    )

    # 构建模型
    model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")  # 加载 ImageNet 预训练
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)  # 背景 + 肺炎

    model.to(args.device)

    # 优化器
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0005)

    # 训练循环
    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        avg_loss = train_one_epoch(model, optimizer, train_loader, args.device, epoch)

        # 保存最佳模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(args.output_dir, "fastercnn_pneumonia_best.pth"))
            print(f"✅ 新最佳模型已保存 (Loss: {best_loss:.4f})")

    # 保存最终模型
    torch.save(model.state_dict(), os.path.join(args.output_dir, "fastercnn_pneumonia_final.pth"))
    print("🎉 训练完成！")

if __name__ == "__main__":
    main()
