import sys
from PyQt5.QtWidgets import QApplication
from ui import CowTrackingApp 


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")        

    window = CowTrackingApp()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
