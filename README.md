# SignBridge · v0.3 research preview

A lightweight, offline-first web assistant for Indian Sign Language (ISL) and American Sign Language (ASL). It converts recognized isolated signs or fingerspelling and manual phrases into editable text, and can speak using a local system voice. Built entirely on a cloud development computer; no laptop development dependencies or paid APIs.

**Sign languages are distinct natural languages, not universal gestures or Braille.** This is an experimental limited-vocabulary recognition assistant. It is not a validated fluent sentence translator or a replacement for a qualified interpreter. Do not rely on it in medical, emergency, legal, or other high-stakes communication.

## Quick start (Windows / macOS / Linux)
1. Extract the project ZIP or clone the repository after it has been published.
2. Install Python 3.9+ if unavailable; no pip packages or Node installation are required to run the app.
3. In the folder, run `python serve.py` (Windows: `py serve.py`; Linux/macOS: `python3 serve.py`).
4. Open http://localhost:8765 in Chromium/Chrome/Edge or another compatible secure-context browser.
5. Choose ASL or ISL and tap **Start camera**. Give browser camera permission. ASL letters appear as candidates; select **Add sign** or enable ASL letter auto-add in Settings. For ISL, select **Translate one sign**, wait for the cue, perform one sign within the chosen 2–3 seconds, and verify the candidate before adding.
6. **Speak** uses only a device-installed local voice. Copy or edit the text directly; type Hindi yourself or choose Hindi quick phrases. No text is uploaded.

No Internet is needed for local serving; all inference assets are included. In a hosted browser, the interface loads first and the camera assets are cached on first camera use. Use `python3 serve.py --verify` to check the supplied SHA-256 asset manifest before starting. A checksum manifest detects accidental alteration, not publisher authenticity. If deployed to a static HTTPS host, the service worker caches the same-origin assets on first load for offline reuse. The app requires HTTPS or localhost for camera access. Python's server is loopback-only and intentionally has no API or upload routes. On Android, use a compatible HTTPS static host; a localhost server on a different machine is not a secure origin.

## What works
- Hand tracking with MediaPipe WASM, two hands, no frame persistence or uploads.
- ASL: 24 static fingerspelled letters, a quantized neural network trained with two licensed landmark datasets and a plausibility gate. J and Z require motion and are excluded.
- ISL: quantized seven-word research classifier (friend, hello, hospital, market, okay, school, thank you), with explicit isolated-sign capture, high-confidence abstention and agreement across multiple timing windows. Hospital and market were not confirmed in the held-out clip evaluation. Experimental continuous suggestions are off by default.
- Train personalized ASL or ISL words locally with repeated 1.2-second captures of landmark sequences. Delete examples from Settings.
- Camera switch, explicit stop, automatic stop on hidden tab, editable output, copy, manual phrase board (English/Hindi), local text-to-speech, optional stable ASL auto-add.
- Fast 320×240 / 15 FPS and Detail 640×480 / 20 FPS are targets, not measured guarantees. Inference is throttled by runtime, one frame at a time, with a classic worker plus compatibility fallback. Independent downscaling enforces the selected inference resolution even if the camera ignores requested constraints. Eco requests one hand for ASL unless two-hand personal signs are enabled; ISL uses two. Optional low-light brightness adjustment is experimental. Actual frame rates depend on the device.

## Limitations & validation
- ASL static model: CC0 and MIT landmark training, with held-out **files/frames**, not signer-independent. Real-image tests are much harder; see the measured coverage in docs/VALIDATION.md.
- ISL: research vocabulary from a licensed INCLUDE subset; temporal hand-only features cannot distinguish all signs, facial grammar or regional variants. Isolated capture is the default because overlapping live windows have produced incorrect candidates in real-video cloud tests. Accuracy on unseen people, low-grade cameras, quick signing, lighting and occlusion must be tested with fluent signers.
- Confidence is a heuristic, not calibrated probability of correctness. Verify every output; auto-add is opt-in. A new signer may need personal examples.
- The manual phrase board is **not** a sign classifier. Hindi output is translated quick phrases and local speech selection, not machine translation of arbitrary English.
- No universal-sign claim, no face recognition, no identity matching, no remote streaming.

## Development & test
- `npm test` runs built-in Node tests (Node 20+), with no package install.
- `python3 tests/browser_smoke.py` with Playwright and Chromium installed, with the local server running, runs synthetic-camera UI tests. Set CHROMIUM_PATH to the installed browser executable, if needed.
- `tools/train_asl.py`: Python / NumPy / scikit-learn, takes source dataset ZIP. Exports compact JSON model.
- `tools/extract_isl_features.py` and `tools/train_temporal.py`: OpenCV / MediaPipe extraction and compact quantized classifier; `tools/train_asl_robust.py` and `tools/calibrate_asl_ood.py` train the static classifier and plausibility gate. The app does not require any of these heavy training packages.
- See ATTRIBUTION.md for asset sources, SECURITY.md for deployment constraints, docs/VALIDATION.md for actual checks, and docs/DEPLOYMENT.md for HTTPS hosting.

## Architecture
`public/app.js` controls UI, camera, state and local speech; `vision-worker.js` handles CPU WASM hand inference, `recognition.js` scores static and temporal models and validates personal examples, service worker caches immutable local assets, Python serves them with security headers. Sessions stay in memory; only explicit user-trained landmark examples are persisted. No login, tracking, analytics, external API, or backend database.

## v0.3 simplified operation
The home screen shows only language selection, camera, translation text, and essential confirmation/speech actions. Camera and model options, teaching, diagnostics and speech settings are in Settings. In default ISL mode the camera preview does not continuously run inference; it warms the worker once and analyzes only an explicitly requested isolated sign. Automatic GPU acceleration is attempted on hardware WebGL, with CPU fallback. Software graphics renderers are not selected for GPU acceleration. The model vocabulary and research limitations are unchanged.
