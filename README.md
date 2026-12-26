# SignBridge · v0.1 research prototype

A lightweight, offline-first web assistant for Indian Sign Language (ISL) and American Sign Language (ASL). It converts recognized isolated signs or fingerspelling and manual phrases into editable text, and can speak using a local system voice. Built entirely on a cloud development computer; no laptop development dependencies or paid APIs.

**Sign languages are distinct natural languages, not universal gestures or Braille.** This is an experimental limited-vocabulary recognition assistant. It is not a validated fluent sentence translator or a replacement for a qualified interpreter. Do not rely on it in medical, emergency, legal, or other high-stakes communication.

## Quick start (Windows / macOS / Linux)
1. Extract the project ZIP or clone the repository after it has been published.
2. Install Python 3 if unavailable; no pip packages or Node installation are required to run the app.
3. In the folder, run `python serve.py` (Windows: `py serve.py`; Linux/macOS: `python3 serve.py`).
4. Open http://localhost:8765 in Chromium/Chrome/Edge or another compatible secure-context browser.
5. Choose ASL or ISL and tap **Start camera**. Give browser camera permission. Signs appear as candidates; select **Add sign** or enable ASL letter auto-add in Settings.
6. **Speak** uses only a device-installed local voice. Copy or edit the text directly; type Hindi yourself or choose Hindi quick phrases. No text is uploaded.

No Internet is needed for local serving; all inference assets are included. If deployed to a static HTTPS host, the service worker caches the same-origin assets on first load for offline reuse. The app requires HTTPS or localhost for camera access. Python's server is loopback-only and intentionally has no API or upload routes. On Android, use a compatible HTTPS static host; a localhost server on a different machine is not a secure origin.

## What works
- Hand tracking with MediaPipe WASM, two hands, no frame persistence or uploads.
- ASL: compact neural network trained on 24 static letters, excluding the dynamic J and Z.
- ISL: small temporal prototype vocabulary pack, separate from ASL; unknown signs abstain.
- Train personalized ASL or ISL words locally with repeated 1.2-second captures of landmark sequences. Delete examples from Settings.
- Camera switch, explicit stop, automatic stop on hidden tab, editable output, copy, manual phrase board (English/Hindi), local text-to-speech, optional stable ASL auto-add.
- Eco 320×240 / 12 FPS and Balanced 640×480 / 20 FPS are targets, not measured guarantees. Inference is throttled by runtime, one frame at a time, with a worker plus compatibility fallback. Actual frame rates depend on the device.

## Limitations & validation
- Static ASL model: trained using CC0 landmark data. Held-out **frames** are not signer-independent; near-duplicate or same-signer examples may inflate evaluation. Not a benchmark of real camera accuracy.
- ISL: research vocabulary from a small licensed subset of INCLUDE; temporal hand-only features cannot distinguish all signs, posture/facial grammar or regional variants. Isolated-sign examples, not continuous translation. Accuracy on unseen people, low-grade cameras, quick signing, lighting and occlusion must be tested with fluent signers.
- Confidence is a heuristic, not calibrated probability of correctness. Verify every output; auto-add is opt-in. A new signer may need personal examples.
- The manual phrase board is **not** a sign classifier. Hindi output is translated quick phrases and local speech selection, not machine translation of arbitrary English.
- No universal-sign claim, no face recognition, no identity matching, no remote streaming.

## Development & test
- `npm test` runs built-in Node tests (Node 20+), with no package install.
- `python3 tests/browser_smoke.py` with Playwright and Chromium installed, with the local server running, runs synthetic-camera UI tests. Set CHROMIUM_PATH to the installed browser executable, if needed.
- `tools/train_asl.py`: Python / NumPy / scikit-learn, takes source dataset ZIP. Exports compact JSON model.
- `tools/train_isl.py`: Python / NumPy / OpenCV / MediaPipe, takes licensed INCLUDE clips in word folders. Exports temporal prototypes. The app does not require any of these heavy training packages.
- See ATTRIBUTION.md for asset sources, SECURITY.md for deployment constraints and docs/VALIDATION.md for actual checks.

## Architecture
`public/app.js` controls UI, camera, state and local speech; `vision-worker.js` handles CPU WASM hand inference, `recognition.js` scores static and temporal models and validates personal examples, service worker caches immutable local assets, Python serves them with security headers. Sessions stay in memory; only explicit user-trained landmark examples are persisted. No login, tracking, analytics, external API, or backend database.
