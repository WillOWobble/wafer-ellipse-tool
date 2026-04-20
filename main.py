import tkinter as tk
from ui import WaferToolApp


def main():
    root = tk.Tk()
    app = WaferToolApp(root)
    app.run()


if __name__ == "__main__":
    main()