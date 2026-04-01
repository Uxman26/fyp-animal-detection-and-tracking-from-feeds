"""
main.py
-------
Entry point for the Animal Detection & Tracking System.

Run:
    python main.py

Requirements (install once):
    pip install -r requirements.txt
"""

import sys
from PyQt5.QtWidgets import QApplication
from ui import CowTrackingApp


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")          # consistent look across platforms

    window = CowTrackingApp()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
