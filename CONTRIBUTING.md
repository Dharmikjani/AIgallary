# Contributing to DJ Gallery

Thanks for contributing! Keep changes focused, offline-safe, and verified before opening a pull request.

## Development Setup
1. Install JDK 17, Android SDK 34, and Python 3.8+.
2. Download the ONNX models (ignored by Git due to GitHub's 100 MB file limit):
   ```bash
   python scripts/download_models.py
   ```
3. Run checks before pushing:
   ```bash
   ./gradlew testDebugUnitTest assembleDebug
   ```

## Guidelines
- **100% Offline:** Do not add `INTERNET` permission or telemetry SDKs.
- **User Photo Safety:** Never modify or delete original user media without Android `MediaStore` confirmation intents.
- **Model Assets:** Do not commit `.onnx`, `.apk`, or `.aab` files to Git.
- **Commit Style:** Use clear, descriptive messages (e.g., `fix: ...`, `feat: ...`, `docs: ...`).
