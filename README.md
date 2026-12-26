# SignBridge · v0.4 research preview

A lightweight, offline-first web assistant for Indian Sign Language (ISL) and American Sign Language (ASL). It converts recognized isolated signs or fingerspelling and manual phrases into editable text, and can speak using a local system voice. Built entirely on a cloud development computer; no laptop development dependencies or paid APIs.

**Sign languages are distinct natural languages, not universal gestures or Braille.** This is an experimental limited-vocabulary recognition assistant. It is not a validated fluent sentence translator or a replacement for a qualified interpreter. Do not rely on it in medical, emergency, legal, or other high-stakes communication.

## Quick start (Windows / macOS / Linux)
1. Extract the project ZIP or clone the repository.
2. Install Python 3.9+ if unavailable; no pip packages or Node installation are required to run the app.
3. In the folder, run `python serve.py` (Windows: `py serve.py`; Linux/macOS: `python3 serve.py`).
4. Open http://localhost:8765 in Chromium/Chrome/Edge or another compatible secure-context browser.
5. Choose ISL or ASL, tap **Start camera** once and allow camera access. Wait for the camera to be ready. Recognized signs appear directly in **Translation**. Check the text, edit it or use **Undo**. Tap **Stop** when finished.
6. **Speak** uses only a device-installed local voice. Copy or edit the text directly; type Hindi yourself or choose Hindi quick phrases. No text is uploaded.

No Internet is needed for local serving; all inference assets are included. In a hosted browser, the interface loads first and the camera assets are cached on first camera use. Use `python3 serve.py --verify` to check the supplied SHA-256 asset manifest before starting. A checksum manifest detects accidental alteration, not publisher authenticity. If deployed to a static HTTPS host, the service worker caches the same-origin assets on first load for offline reuse. The app requires HTTPS or localhost for camera access. Python's server is loopback-only and intentionally has no API or upload routes. On Android, use a compatible HTTPS static host; a localhost server on a different machine is not a secure origin.

## Live use

- **ASL** — Hold one letter steady for three matching detections. Move to the next letter or lower your hand for at least three scans before repeating a letter. Tap **Space** between words.
- **ISL** — Show one supported word at a time. Pause for about half a second or lower your hands between signs. Lower your hands to repeat a word. If the text stays blank, try again with both hands visible and a clear gap. The live model often misses signs, even on licensed reference clips.
- **Manual review** — In **Settings**, turn off auto-add for the selected language. For ASL, check the suggestion and tap **Add**. For ISL, tap **Translate one sign**, wait for the cue, sign for 2–3 seconds and tap **Add** only if correct. Manual ISL leaves inference idle between captures. Settings apply for the current page session.

## What works
- Hand tracking with MediaPipe WASM, two hands, no frame persistence or uploads.
- ASL: 24 static fingerspelled letters, a quantized neural network trained with two licensed landmark datasets and a plausibility gate. J and Z require motion and are excluded.
- ISL: quantized seven-word research classifier (friend, hello, hospital, market, okay, school, thank you), with automatic gesture boundaries and confidence checks. The older isolated-capture consensus accepted 6 of 21 held-out clips correctly. This is separate from live performance. Hospital and market had no accepted examples in the original held-out evaluation.
- Train personalized ASL or ISL words locally with repeated 1.2-second captures of landmark sequences. Delete examples from Settings.
- Camera switch, explicit stop, automatic stop on hidden tab, editable output, copy, manual phrase board (English/Hindi), local text-to-speech, automatic text entry and optional manual review.
- Fast 320×240 / 15 FPS and Detail 640×480 / 20 FPS are targets, not measured guarantees. Inference is throttled by runtime, one frame at a time, with a classic worker plus compatibility fallback. Independent downscaling enforces the selected inference resolution even if the camera ignores requested constraints. Eco requests one hand for ASL unless two-hand personal signs are enabled; ISL uses two. Optional low-light brightness adjustment is experimental. Actual frame rates depend on the device.

## Limitations & validation
- ASL static model: CC0 and MIT landmark training, with held-out **files/frames**, not signer-independent. Real-image tests are much harder; see the measured coverage in docs/VALIDATION.md.
- ISL: research vocabulary from a licensed INCLUDE subset; temporal hand-only features cannot distinguish all signs, facial grammar or regional variants. Earlier overlapping windows produced incorrect words. Live entry now scores only bounded segments after a pause or hand release. It can still guess wrong or leave the text empty. Accuracy on unseen people, low-grade cameras, quick signing, lighting and occlusion must be tested with fluent signers.
- Confidence is a heuristic, not calibrated probability of correctness. Verify every output. Auto-add is enabled by default. A new signer may need personal examples.
- The manual phrase board is **not** a sign classifier. Hindi output is translated quick phrases and local speech selection, not machine translation of arbitrary English.
- No universal-sign claim, no face recognition, no identity matching, no remote streaming.

## Development & test
- `npm test` runs built-in Node tests (Node 20+), with no package install.
- `python3 tests/browser_smoke.py` with Playwright and Chromium installed, with the local server running, runs synthetic-camera UI tests. Set CHROMIUM_PATH to the installed browser executable, if needed.
- `python3 tests/browser_live.py Y.y4m --lang ASL` tests a held Y through Start, automatic entry, Undo and manual confirmation. For real ISL use `python3 tests/browser_live.py hello.y4m --lang ISL --seconds 56.4 --clips 8` with the matching spaced sequence described in [validation](docs/VALIDATION.md). The ISL test allows abstention and reports the actual editor contents. Use only licensed or consented inputs. Fixtures are excluded from Git.
- `tools/train_asl.py`: Python / NumPy / scikit-learn, takes source dataset ZIP. Exports compact JSON model.
- `tools/extract_isl_features.py` and `tools/train_temporal.py`: OpenCV / MediaPipe extraction and compact quantized classifier; `tools/train_asl_robust.py` and `tools/calibrate_asl_ood.py` train the static classifier and plausibility gate. The app does not require any of these heavy training packages.
- See ATTRIBUTION.md for asset sources, SECURITY.md for deployment constraints, docs/VALIDATION.md for actual checks, and docs/DEPLOYMENT.md for HTTPS hosting.

## Architecture
`public/app.js` controls UI, camera, state and local speech; `vision-worker.js` runs hand inference with hardware GPU detection and CPU fallback, `recognition.js` scores static and temporal models and validates personal examples, service worker caches immutable local assets, Python serves them with security headers. Sessions stay in memory; only explicit user-trained landmark examples are persisted. No login, tracking, analytics, external API, or backend database.
