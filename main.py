import sys
from PySide6.QtWidgets import (
    QApplication, QWidget, QPushButton, QLabel,
    QFileDialog, QTextEdit,
    QVBoxLayout, QHBoxLayout, QSizePolicy
)
from PySide6.QtGui import QPixmap
from PySide6.QtCore import Qt
from loaders.Brain_model_loader import brain_predict_image, BRAIN_CLASS
from loaders.Skin_model_loader import skin_predict_image, SKIN_CLASSES
from widgets.image_drop import ImageDropLabel


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("AI Medical Diagnosis")
        self.resize(900, 600)

        self.mode = "mri"
        self.current_pixmap = None

        self.mri_btn = QPushButton("Upload MRI Image")
        self.skin_btn = QPushButton("Upload Skin Image")

        for btn in [self.mri_btn, self.skin_btn]:
            btn.setCheckable(True)
            btn.setMinimumHeight(100)
        
        self.mri_btn.setChecked(True)
        self.mri_btn.clicked.connect(self.set_mri_mode)
        self.skin_btn.clicked.connect(self.set_skin_mode)
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.mri_btn)
        button_layout.addWidget(self.skin_btn)

        self.image_container = QWidget()
        self.image_layout = QVBoxLayout(self.image_container)
        self.image_layout.setContentsMargins(0,0,0,0)
        self.image_layout.setSpacing(10)
        self.image_label = ImageDropLabel()
        self.image_label.fileDropped.connect(self.load_image)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setAcceptDrops(True)
        self.image_label.setText("Drag & Drop Image Here")
        self.image_label.setScaledContents(False)
        self.image_layout.addWidget(self.image_label)

        self.browse_btn = QPushButton("Browse Image")
        self.browse_btn.setObjectName("browseButton")
        self.browse_btn.clicked.connect(self.open_file_dialog)
        self.browse_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        browse_btn_layout = QHBoxLayout()
        browse_btn_layout.addStretch(1)
        browse_btn_layout.addWidget(self.browse_btn)
        browse_btn_layout.addStretch(1)
        self.image_layout.addLayout(browse_btn_layout)

        self.result_box = QTextEdit()
        self.result_box.setFrameStyle(QTextEdit.NoFrame)
        self.result_box.setReadOnly(True)
        self.result_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        content_layout = QHBoxLayout()
        content_layout.addWidget(self.image_container)
        content_layout.addWidget(self.result_box)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)
        main_layout = QVBoxLayout()
        main_layout.addLayout(button_layout)
        main_layout.addLayout(content_layout)
        self.setLayout(main_layout)

    def set_mri_mode(self):
        self.mode = "mri"
        self.mri_btn.setChecked(True)
        self.skin_btn.setChecked(False)

    def set_skin_mode(self):
        self.mode = "skin"
        self.skin_btn.setChecked(True)
        self.mri_btn.setChecked(False)

    def open_file_dialog(self):
        file_path, _ = QFileDialog.getOpenFileName(self)
        if file_path:
            self.load_image(file_path)

    def update_image_preview(self):
        if not self.current_pixmap:
            return

        # Scale pixmap to fit the container
        scaled = self.current_pixmap.scaled(
            self.image_container.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled)

    def load_image(self, file_path):
        self.current_pixmap = QPixmap(file_path)
        self.update_image_container_size()  # adjust container if needed
        self.update_image_preview()         # scale pixmap inside container

        if self.mode == "mri":
            self.run_brain_prediction(file_path)
        else:
            self.run_skin_prediction(file_path)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_image_container_size()
        self.update_image_preview()

    def update_image_container_size(self):
        # Half window width
        half_width = self.width() // 2
        # Available height under buttons
        available_height = self.height() - self.mri_btn.height() - 40
        # Fix container size
        self.image_container.setFixedSize(half_width, available_height)

    def run_brain_prediction(self, file_path):
        vgg_class, vgg_conf = brain_predict_image(file_path, "vgg19")
        eff_class, eff_conf = brain_predict_image(file_path, "efficientnetv2b2")
        result = f"""

<b>VGG19 Prediction:</b> {BRAIN_CLASS[vgg_class]}<br>
Confidence: <b>{vgg_conf*100:.2f}%</b><br><br>

<b>EfficientNetV2B2 Prediction:</b> {BRAIN_CLASS[eff_class]}<br>
Confidence: <b>{eff_conf*100:.2f}%</b>
"""
        self.result_box.setHtml(result)
    def run_skin_prediction(self, file_path):
        pred, conf = skin_predict_image(file_path)
        result = f"""

<b>Prediction:</b> {SKIN_CLASSES[pred]}<br>
Confidence: <b>{conf*100:.2f}%</b>
"""
        self.result_box.setHtml(result)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    with open("style.qss", "r") as f:
        app.setStyleSheet(f.read())

    window = MainWindow()
    window.show()
    sys.exit(app.exec())