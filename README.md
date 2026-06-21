水上目标检测，如无人机海面搜救、水域监控等场景中如何使用YOLOV8模型训练水上海上目标检测数据集 海上浮标船只人员检测数据集
@[toc]


水上目标检测，如无人机海面搜救、水域监控等场景中如何使用YOLOV8模型训练水上海上目标检测数据集 海上浮标船只人员检测数据集

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f574491416d34171a652ae2cfed6e64c.png)
train: \images\train
val: images\val
test: images\test
nc: 6

3600张：


```yaml
names: ['人', '风帆/桨板', '船', '浮标', '帆船', '皮划艇']
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7d2cee0bf27c45d2af2d05d8e52eda7b.png)

### 详细对照：

| 英文 | 中文 |
|------|------|
| human | 人 |
| wind/sup-board | 风帆/桨板（如：站立式桨板，SUP） |
| boat | 船（泛指小型机动船等） |
| bouy | 浮标 |
| sailboat | 帆船（专指有帆的船只） |
| kayak | 皮划艇 |

> ✅ 说明：该类别常用于水上目标检测，如无人机海面搜救、水域监控等场景。
> ![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9eeeff8c010243de84de5b9ef00749ee.png)


1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/90173ed2c62d4195b2d3fd8a0a731012.png)
水上目标检测，如无人机海面搜救、水域监控等场景中如何使用YOLOV8模型训练水上海上目标检测数据集 海上浮标船只人员检测数据集

1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/358bd48e555a452f878f4dc7642f661c.png)

## ✅ 数据集概览

| 项目 | 内容 |
|------|------|
| **数据集名称** | 海上搜救目标检测数据集 |
| **图像总数** | 3600 张 |
| **类别数量** | 6 类 |
| **类别标签** | `human`, `wind/sup-board`, `boat`, `bouy`, `sailboat`, `kayak` |
| **标注格式** | YOLO 格式 `.txt`（每图一标） |
| **已划分数据集** | train / val / test（具体比例可按默认 70%/20%/10% 或自定义） |
| **适用任务** | 多目标检测、海上目标识别、无人机辅助搜救系统 |
| **推荐模型** | YOLOv8（Ultralytics） |

> ⚠️ 注意：`wind/sup-board` 中的 `/` 可能导致路径或标签解析问题，建议替换为下划线：`wind_sup_board`

---

我们为你提供从 **环境搭建 → 数据准备 → 模型训练 → 推理 → 评估 → 部署** 的完整流程。

---

# 🚀 一、环境搭建（CUDA + Anaconda + Python + 依赖）

### 1. 检查 CUDA 驱动

```bash
nvidia-smi
```

- 确保 GPU 正常工作
- 推荐 CUDA 11.8 或 12.1

---

### 2. 安装 Anaconda

下载地址：[https://www.anaconda.com/products/distribution](https://www.anaconda.com/products/distribution)

---

### 3. 创建 Python 虚拟环境

```bash
# 创建环境
conda create -n sea_rescue python=3.9

# 激活环境
conda activate sea_rescue
```

---

### 4. 安装必要依赖

```bash
# 安装 PyTorch（以 CUDA 11.8 为例）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 Ultralytics YOLOv8
pip install ultralytics

# 安装其他工具
pip install opencv-python numpy matplotlib tqdm pillow seaborn pandas scikit-image
```

✅ 验证安装：

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())  # 应输出 True
```

---

# 📂 二、数据集结构（假设已划分好）

```
sea_rescue_dataset/
├── images/
│   ├── train/        # 如 2520 张 (70%)
│   ├── val/          # 如 720 张 (20%)
│   └── test/         # 如 360 张 (10%)
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

> ✅ 确保 `.txt` 文件为 YOLO 格式：`class_id x_center y_center width height`（归一化）

---

# 📄 三、创建 `data.yaml` 文件

```yaml
# sea_rescue_dataset/data.yaml
train: sea_rescue_dataset/images/train
val: sea_rescue_dataset/images/val
test: sea_rescue_dataset/images/test

nc: 6
names: ['human', 'wind_sup_board', 'boat', 'bouy', 'sailboat', 'kayak']
```

> 🔔 关键点：
> - 将 `wind/sup-board` 改为 `wind_sup_board`（避免 `/` 导致路径错误）
> - 确保所有 `.txt` 文件中的类别 ID 与 `names` 列表顺序一致（0~5）

---

# 🚀 四、训练代码（`train.py`）—— 使用 YOLOv8 官方预训练模型

```python
# train.py
from ultralytics import YOLO

def train_sea_rescue_model():
    # 加载官方预训练模型（推荐使用 yolov8m 或 yolov8l）
    model = YOLO('yolov8m.pt')  # 可换为 'yolov8l.pt' 获取更高精度

    # 开始训练
    results = model.train(
        data='sea_rescue_dataset/data.yaml',  # 指向 data.yaml
        epochs=300,                           # 中等数据集，建议 200~300 轮
        imgsz=640,                            # 可尝试 1280 提升小目标识别能力
        batch=32,                             # 显存足够可用 32 或 64
        name='sea_rescue_yolov8m_640',
        project='runs/sea_rescue',
        device=0,                             # 使用 GPU
        workers=8,
        optimizer='AdamW',
        lr0=0.001,
        patience=50,                          # 早停：50 轮无提升则停止
        augment=True,                         # 启用数据增强
        mosaic=1.0,                           # Mosaic 增强
        mixup=0.2,                            # MixUp 增强
        copy_paste=0.3,                       # Copy-Paste 增强（对海上漂浮小目标非常有效）
        close_mosaic=30,                      # 最后几轮关闭 Mosaic
        cache='disk',                         # 缓存图像到磁盘加速训练
        val=True,                             # 每轮都验证
        fraction=1.0                          # 使用全部数据
    )
    print("✅ 训练完成！")
    return results

if __name__ == "__main__":
    train_sea_rescue_model()
```

> 📌 模型保存路径：`runs/sea_rescue/sea_rescue_yolov8m_640/weights/best.pt`

---

# 🔍 五、推理代码（`infer.py`）—— 检测海上目标

```python
# infer.py
from ultralytics import YOLO
import cv2

def detect_sea_objects(model_path, source, conf=0.4, imgsz=640):
    """
    检测海上目标（人、船、浮标等）
    :param model_path: 训练好的模型路径
    :param source: 图像/视频/摄像头
    :param conf: 置信度阈值
    :param imgsz: 输入尺寸
    """
    model = YOLO(model_path)
    results = model(source, conf=conf, imgsz=imgsz, stream=True)

    for r in results:
        im_array = r.plot()  # 绘制边界框和标签
        im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)

        # 显示或保存
        if isinstance(source, str) and source.endswith(('.jpg', '.png', '.jpeg')):
            cv2.imwrite('sea_rescue_result.jpg', im)
            print("✅ 结果已保存为 sea_rescue_result.jpg")
        else:
            cv2.imshow('Marine Rescue Detection', im)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    model_path = 'runs/sea_rescue/sea_rescue_yolov8m_640/weights/best.pt'

    # 图像检测
    detect_sea_objects(model_path, 'test_sea.jpg')

    # 视频检测（如无人机拍摄的海面视频）
    # detect_sea_objects(model_path, 'drone_sea_video.mp4')

    # 实时摄像头检测
    # detect_sea_objects(model_path, 0)
```

---

# 📊 六、评估代码（`evaluate.py`）—— 获取 mAP、Precision、Recall

```python
# evaluate.py
from ultralytics import YOLO

def evaluate_model():
    model = YOLO('runs/sea_rescue/sea_rescue_yolov8m_640/weights/best.pt')

    metrics = model.val(
        data='sea_rescue_dataset/data.yaml',
        split='test',                  # 使用测试集评估
        batch=32,
        imgsz=640,
        device=0,
        save_json=True,                # 生成 COCO 风格 JSON
        conf=0.001
    )

    print(f"mAP@50: {metrics.box.map50:.4f}")
    print(f"mAP@50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.p:.4f}")
    print(f"Recall: {metrics.box.r:.4f}")
    print(f"F1-score: {metrics.box.f1.mean():.4f}")

    # 输出各类别 AP
    for i, name in enumerate(metrics.names):
        print(f"AP {name}: {metrics.box.ap[i]:.4f}")

    return metrics

if __name__ == "__main__":
    evaluate_model()
```

---

# 🏁 七、主流程脚本（`main.py`）

```python
# main.py
import os

def main():
    print("🚤 海上搜救目标检测系统启动...")

    print("🏋️ 正在训练模型...")
    os.system("python train.py")

    print("📊 正在评估模型...")
    os.system("python evaluate.py")

    print("🔍 正在进行推理测试...")
    os.system("python infer.py")

    print("✅ 全流程完成！")

if __name__ == "__main__":
    main()
```

---

# 📦 八、模型导出（ONNX / TensorRT）用于部署

```python
# export.py
from ultralytics import YOLO

model = YOLO('runs/sea_rescue/sea_rescue_yolov8m_640/weights/best.pt')
model.export(
    format='onnx',
    dynamic=True,
    simplify=True,
    imgsz=640
)
print("✅ 已导出为 ONNX 模型，可用于边缘设备（Jetson、无人机、船载设备）")
```

支持格式：
- `onnx` → ONNX Runtime
- `engine` → TensorRT（高性能）
- `tflite` → Android / Edge TPU
- `coreml` → iOS

---



---

以上文字及代码仅供参考学习。
