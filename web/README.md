# DJ Gallery Desktop (Web UI)

100% offline Windows laptop gallery running strictly on `http://127.0.0.1:8765` with the exact same **`SCRFD-10G` + `AdaFace IR-101` (`BGR`, Horizontal Flip TTA)** stack as the Android app, plus **video keyframe face grouping** with timestamp seek.

## Run
Double-click `start.bat` or run:
```bash
python server.py
```

## Notes
- Reuses existing `.onnx` models from `..\app\app\src\main\assets\models\` or `c:\Users\91826\Downloads\dj gallary project\app\src\main\assets\models\` (no duplicate 280 MB download).
- All indexed folders are strictly **read-only**; original files are never modified or deleted.
- Database & generated thumbnails live in `data/`.
