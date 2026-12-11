# -*- mode: python ; coding: utf-8 -*-

import os
from PyInstaller.utils.hooks import collect_all, collect_submodules

datas = [
    ("Models\\blaze_face_short_range.tflite", "Models"),
    ("Models\\u2net_portrait.pth", "Models"),
]
if os.path.exists("Models\\face_landmarker.task"):
    datas.append(("Models\\face_landmarker.task", "Models"))
binaries = []
hiddenimports = [
    "app_paths",
    "theme",
    "ui_widgets",
    "pipeline_worker",
    "PreProcessing",
    "Sketch",
    "Vectorize",
    "GCode",
    "Jog",
    "Send_GCode",
    "model",
    "model.u2net",
    "PIL.ImageTk",
    "PIL._tkinter_finder",
    "onnxruntime",
    "numba",
    "scipy.ndimage",
]

for pkg in ("mediapipe", "rembg", "pymatting", "skimage"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

hiddenimports += collect_submodules("serial")

excludes = [
    "matplotlib",
    "pandas",
    "seaborn",
    "transformers",
    "xgboost",
    "mujoco",
    "torchvision",
    "IPython",
    "jupyter",
    "pytest",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
]

a = Analysis(
    ["gui_app.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SketchDrawingGUI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SketchDrawingGUI",
)
