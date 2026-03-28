import os
import cv2
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut

class RSNADataset(Dataset):
    def __init__(self, csv_file, dicom_dir, transforms=None):
        """
        Args:
            csv_file (str): 标注文件路径（如 stage_2_train_labels.csv）
            dicom_dir (str): DICOM 图像目录
            transforms (callable, optional): 数据增强
        """
        self.df = pd.read_csv(csv_file)
        # 过滤掉无 bbox 的负样本（target=0 且 x==1）
        self.df = self.df[~((self.df['Target'] == 0) & (self.df['x'] == 1))]
        self.image_ids = self.df['patientId'].unique()
        self.dicom_dir = dicom_dir
        self.transforms = transforms

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        patient_id = self.image_ids[idx]
        img_path = os.path.join(self.dicom_dir, f"{patient_id}.dcm")
    
        # 读取 DICOM 图像（同前）
        dicom = pydicom.dcmread(img_path)
        img = apply_voi_lut(dicom.pixel_array, dicom)
        if dicom.PhotometricInterpretation == "MONOCHROME1":
            img = np.amax(img) - img
        img = (img - img.min()) / (img.max() - img.min() + 1e-6)
        img = (img * 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        # 获取该 patient 的所有 bbox
        boxes_df = self.df[self.df['patientId'] == patient_id]
        boxes = []
        for _, row in boxes_df.iterrows():
            if row['Target'] == 1 and not (np.isnan(row['x']) or row['x'] == 1):  # 防御性检查
                x, y, w, h = row['x'], row['y'], row['width'], row['height']
                boxes.append([x, y, x + w, y + h])

        # ✅ 关键修复：确保 boxes 是二维数组
        if len(boxes) == 0:
            boxes = torch.empty((0, 4), dtype=torch.float32)
            labels = torch.empty((0,), dtype=torch.int64)
            area = torch.empty((0,), dtype=torch.float32)
            iscrowd = torch.empty((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.ones((len(boxes),), dtype=torch.int64)
            area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
            iscrowd = torch.zeros((len(boxes),), dtype=torch.int64)

        image_id = torch.tensor([idx])

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": image_id,
            "area": area,
            "iscrowd": iscrowd
        }

        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return img, target
