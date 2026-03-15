from PySide6.QtWidgets import QLabel
from PySide6.QtCore import Qt, Signal


class ImageDropLabel(QLabel):
    fileDropped = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignCenter)
        self.setText("Drag & Drop Image Here")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            file_path = event.mimeData().urls()[0].toLocalFile()

            if file_path.lower().endswith((".png",".jpg",".jpeg")):
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event):
        file_path = event.mimeData().urls()[0].toLocalFile()
        self.fileDropped.emit(file_path)