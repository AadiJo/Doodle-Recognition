# 基于MobileNet和OpenCV的涂鸦识别

本项目使用在Google QuickDraw数据集上训练的MobileNet模型实现涂鸦识别，允许用户对导入的图像进行识别。

数据可在[此处](https://console.cloud.google.com/storage/browser/quickdraw_dataset/full/numpy_bitmap;tab=objects?prefix=&forceOnObjectsSortingFiltering=false)获取。

## [演示文稿](https://docs.google.com/presentation/d/e/2PACX-1vREyLunXvMVH6btGoeDcjNs8oSg_86lA-3iERS7hUfg6PyyWuqa--s50oJV8PEYvjTOAsjvxJD6dRW5/pub?start=false&loop=false&delayms=5000)

## 功能特性

- 使用QuickDraw数据集训练用于涂鸦识别的MobileNet模型。
- 识别来自`.png`和`.jpg`格式图像中的人手绘涂鸦。

## 依赖环境

- Python 3.x
- TensorFlow
- NumPy
- OpenCV
- Pillow（可选，用于图像处理）
- Matplotlib（可选，用于数据可视化）

## 使用方法

1. 克隆仓库：
`git clone https://github.com/AadiJo/Doodle-Recognition.git`

2. 进入项目目录：
`cd 'your-repo'`

3. 安装依赖：
`pip install -r requirements.txt`

4. 运行主脚本：
`python gui.py`

5. 导入图像：
点击左上角的图标选择一张图像。图像格式要求为32 x 32像素，黑底白画。

6. 识别图像：
点击“Detect”按钮！