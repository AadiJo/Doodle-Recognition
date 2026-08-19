import sys
import os
import numpy as np
import cv2
from collections import Counter
from pathlib import Path
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QGroupBox, QGridLayout,
    QSplitter, QFrame, QSizePolicy
)
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QPixmap, QFont
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
import tensorflow as tf
from tensorflow.keras.applications.mobilenet import preprocess_input

# ---------- 配置 ----------
MODEL_DIR = "models"  # 模型存放目录
CATEGORIES = ['alarm clock', 'airplane', 'apple', 'banana', 'beach', 'bicycle', 'bridge', 'Eiffel Tower']
COLORS = ["salmon", "dodgerblue", "green", "yellow", "tan", "magenta", "slategrey", "teal"]
SHORT_LABELS = ['clock', 'airplane', 'apple', 'banana', 'beach', 'bicycle', 'bridge', 'tower']
MODEL_NAMES = ['S (1K)', 'M (10K)', 'L (50K)', 'XL (120K)']
MODEL_PATHS = [
    'mobilenet_doodle_recognition_8_cat_apr4_32x32_small.h5',
    'mobilenet_doodle_recognition_8_cat_apr4_32x32_med.h5',
    'mobilenet_doodle_recognition_8_cat_apr4_32x32_large.h5',
    'mobilenet_doodle_recognition_8_cat_apr4_32x32_XL.h5'
]

# ---------- 图像预处理 ----------
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"无法读取图像: {img_path}")
    img = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    return img

# ---------- 后台推理线程 ----------
class PredictThread(QThread):
    finished = Signal(list, list)

    def __init__(self, img_path, models):
        super().__init__()
        self.img_path = img_path
        self.models = models

    def run(self):
        try:
            img_array = preprocess_image(self.img_path)
            predictions = []
            probabilities = []
            for model in self.models:
                if model is None:
                    predictions.append("模型缺失")
                    probabilities.append([0]*len(CATEGORIES))
                    continue
                preds = model.predict(img_array, verbose=0)
                idx = np.argmax(preds[0])
                predictions.append(CATEGORIES[idx])
                probabilities.append(preds[0].tolist())
            self.finished.emit(predictions, probabilities)
        except Exception as e:
            print("推理出错:", e)
            self.finished.emit([], [])

# ---------- 饼图 Widget ----------
class PieChartWidget(FigureCanvas):
    def __init__(self, parent=None):
        self.fig = Figure(figsize=(3.0, 2.8), facecolor="#2b2b2b", dpi=100)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot()
        self.ax.set_facecolor("#2b2b2b")
        self.update_data([1]*len(CATEGORIES), SHORT_LABELS, COLORS)
        # 设置固定大小策略
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def update_data(self, sizes, labels, colors, threshold=1.0):
        total = sum(sizes)
        if total == 0:
            return
        percentages = [s/total*100 for s in sizes]
        filtered_sizes, filtered_labels, filtered_colors = [], [], []
        for size, label, color in zip(percentages, labels, colors):
            if size >= threshold:
                filtered_sizes.append(size)
                filtered_labels.append(label)
                filtered_colors.append(color)
        self.ax.clear()
        self.ax.set_facecolor("#2b2b2b")
        if filtered_sizes:
            wedges, texts, autotexts = self.ax.pie(
                filtered_sizes, labels=filtered_labels, autopct='%1.1f%%',
                colors=filtered_colors, textprops={'color': 'white', 'fontsize': 8}
            )
            for autotext in autotexts:
                autotext.set_color('white')
        else:
            self.ax.text(0.5, 0.5, 'No data', ha='center', va='center', color='white', fontsize=10)
        self.draw()

# ---------- 主窗口 ----------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Art Inspector - Doodle Recognition")
        self.setMinimumSize(1000, 700)
        self.setStyleSheet("background-color: #262626;")

        self.models = self.load_models()
        self.current_image_path = None
        self.setup_ui()

    def load_models(self):
        models = []
        for name, path in zip(MODEL_NAMES, MODEL_PATHS):
            full_path = os.path.join(MODEL_DIR, path)
            if not os.path.exists(full_path):
                print(f"警告: 模型文件 {full_path} 不存在")
                models.append(None)
            else:
                try:
                    model = tf.keras.models.load_model(full_path)
                    models.append(model)
                    print(f"加载模型: {name}")
                except Exception as e:
                    print(f"加载模型 {name} 失败: {e}")
                    models.append(None)
        return models

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(15, 15, 15, 15)

        # ---------- 顶部标题 ----------
        title = QLabel("🎨 ART INSPECTOR")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: white; font-size: 32px; font-weight: bold; padding: 5px;")
        main_layout.addWidget(title)

        # ---------- 控制栏 ----------
        control_layout = QHBoxLayout()
        control_layout.setSpacing(10)
        self.btn_select = QPushButton("📂 选择图片")
        self.btn_select.setFixedHeight(35)
        self.btn_select.clicked.connect(self.select_image)
        self.btn_detect = QPushButton("🔍 检测")
        self.btn_detect.setFixedHeight(35)
        self.btn_detect.clicked.connect(self.detect)
        self.btn_detect.setEnabled(False)
        self.image_path_label = QLabel("未选择图片")
        self.image_path_label.setStyleSheet("color: #aaa; font-size: 14px;")
        control_layout.addWidget(self.btn_select)
        control_layout.addWidget(self.btn_detect)
        control_layout.addWidget(self.image_path_label)
        control_layout.addStretch()
        main_layout.addLayout(control_layout)

        # ---------- 主分割区域（图片+预测 左 / 饼图 右） ----------
        splitter = QSplitter(Qt.Horizontal)
        splitter.setStyleSheet("QSplitter::handle { background-color: #555; }")

        # ----- 左面板：图片预览 + 预测结果 -----
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(15)

        # 图片预览
        self.image_label = QLabel()
        self.image_label.setFixedSize(320, 320)
        self.image_label.setStyleSheet("border: 2px solid #555; background: #1e1e1e;")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setText("暂无图片")
        left_layout.addWidget(self.image_label, alignment=Qt.AlignCenter)

        # 最终预测
        self.final_pred_label = QLabel("等待检测...")
        self.final_pred_label.setAlignment(Qt.AlignCenter)
        self.final_pred_label.setStyleSheet("color: #FFD700; font-size: 32px; font-weight: bold;")
        left_layout.addWidget(self.final_pred_label)

        # 各模型预测详情
        self.pred_details = QLabel("")
        self.pred_details.setAlignment(Qt.AlignCenter)
        self.pred_details.setStyleSheet("color: #ccc; font-size: 16px;")
        self.pred_details.setWordWrap(True)
        left_layout.addWidget(self.pred_details)

        left_layout.addStretch()
        splitter.addWidget(left_panel)

        # ----- 右面板：四个饼图 2x2 网格 -----
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(10)

        grid_group = QGroupBox("模型预测概率分布")
        grid_group.setStyleSheet("QGroupBox { color: white; font-size: 16px; border: 1px solid #555; margin-top: 10px; }")
        grid_layout = QGridLayout()
        grid_layout.setSpacing(15)

        self.pie_widgets = []
        for i in range(4):
            # 每个饼图上方加标签
            label = QLabel(MODEL_NAMES[i])
            label.setAlignment(Qt.AlignCenter)
            label.setStyleSheet("color: white; font-size: 14px; font-weight: bold;")
            widget = PieChartWidget()
            self.pie_widgets.append(widget)
            # 放入网格（两行两列）
            row = i // 2
            col = i % 2
            grid_layout.addWidget(label, row*2, col, 1, 1, alignment=Qt.AlignHCenter)
            grid_layout.addWidget(widget, row*2+1, col, 1, 1)

        grid_group.setLayout(grid_layout)
        right_layout.addWidget(grid_group)
        right_layout.addStretch()
        splitter.addWidget(right_panel)

        # 设置分割器比例（左30%，右70%）
        splitter.setSizes([300, 700])
        main_layout.addWidget(splitter, stretch=1)

        # 底部状态栏
        self.statusBar().showMessage("就绪")
        self.statusBar().setStyleSheet("color: #aaa;")

    def select_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "Image Files (*.png *.jpg *.jpeg *.bmp)"
        )
        if file_path:
            self.current_image_path = file_path
            self.image_path_label.setText(os.path.basename(file_path))
            self.btn_detect.setEnabled(True)
            # 显示图片
            pixmap = QPixmap(file_path)
            pixmap = pixmap.scaled(320, 320, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.image_label.setPixmap(pixmap)
            # 重置结果
            self.final_pred_label.setText("等待检测...")
            self.pred_details.setText("")
            for widget in self.pie_widgets:
                widget.update_data([1]*len(CATEGORIES), SHORT_LABELS, COLORS)

    def detect(self):
        if self.current_image_path is None or not os.path.exists(self.current_image_path):
            return
        if all(m is None for m in self.models):
            self.statusBar().showMessage("所有模型加载失败，请检查模型文件")
            return

        self.btn_detect.setEnabled(False)
        self.statusBar().showMessage("推理中，请稍候...")

        self.thread = PredictThread(self.current_image_path, self.models)
        self.thread.finished.connect(self.on_prediction_finished)
        self.thread.start()

    def on_prediction_finished(self, predictions, probabilities):
        self.btn_detect.setEnabled(True)
        self.statusBar().showMessage("推理完成")

        if not predictions or len(predictions) != 4:
            self.final_pred_label.setText("推理失败")
            return

        # 统计有效预测（跳过"模型缺失"）
        valid_preds = [p for p in predictions if p != "模型缺失"]
        if not valid_preds:
            self.final_pred_label.setText("无有效模型")
            return

        counter = Counter(valid_preds)
        most_common = counter.most_common()
        if most_common[0][1] >= 3:
            final = most_common[0][0]
        elif most_common[0][1] == 2 and len(most_common) > 1:
            final = f"{most_common[0][0]} / {most_common[1][0]}"
        else:
            final = valid_preds[0]  # 全不同，用第一个有效预测
        self.final_pred_label.setText(f"🎯 {final}")

        # 显示各模型预测
        details_lines = []
        for name, pred in zip(MODEL_NAMES, predictions):
            if pred == "模型缺失":
                details_lines.append(f"{name}: 模型未加载")
            else:
                details_lines.append(f"{name}: {pred}")
        self.pred_details.setText("\n".join(details_lines))

        # 更新饼图（只有概率有效时才更新）
        for i, probs in enumerate(probabilities):
            if probs and sum(probs) > 0:
                self.pie_widgets[i].update_data(probs, SHORT_LABELS, COLORS, threshold=1.0)

# ---------- 启动 ----------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    # 全局样式（可选）
    app.setStyleSheet("""
        QPushButton {
            background-color: #3a3a3a; color: white;
            border: 1px solid #555; border-radius: 5px;
            padding: 6px 12px;
            font-size: 14px;
        }
        QPushButton:hover { background-color: #4a4a4a; }
        QPushButton:pressed { background-color: #2a2a2a; }
        QPushButton:disabled { color: #777; }
        QLabel { color: white; }
    """)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())