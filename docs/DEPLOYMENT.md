# Deployment and offline operation

SignBridge is a static browser application. **There is no inference server, upload endpoint, database, user account or paid AI API.** The camera and speech processing run on the user's device. A test host serves only the files in `public/`.

## Run locally
Clone this repository and run `python3 serve.py` (Windows: `py serve.py`). Open `http://localhost:8765/` in a modern browser. Localhost is a secure context for camera access. All runtime binaries and model files are committed, so a downloaded clone can be used with the network disconnected.

## Static HTTPS test hosting
Publish **only** `public/` as the static site root. Do not publish training datasets, source metadata, or a Python development server. No build dependencies are needed; a build step such as `test -f public/index.html` and public directory `public` are sufficient.
- Enforce HTTPS; camera permissions do not work on ordinary insecure HTTP except localhost.
- Replicate the HTTP security headers in `serve.py` where the static host supports configurable headers. The page includes a restrictive CSP as a defense in depth; `public/_headers` is provided for hosts that support that syntax. GitHub Pages may not apply all custom headers.
- Serve JavaScript modules with their JavaScript MIME type and WASM with `application/wasm`. Do not rewrite missing asset URLs to index.html.
- No authentication or credentials need to be added to the application code. A private preview may require host sign-in before loading the app.
- The service worker prepares an offline copy after the first successful visit, caching the WASM variant supported by the browser. Do not treat a partial or failed cache as offline-ready. A browser can evict caches under storage pressure.

## Test gates
1. Load the page over HTTPS; verify every model and WASM asset returns HTTP 200 with expected MIME type.
2. Start a camera after explicit browser authorization. Verify no external requests, one in-flight frame, and stale results removed on stop or language change.
3. Test offline reload after cache-ready, mobile and desktop layouts, keyboard navigation, clipboard, manual phrase board, and no-camera failure.
4. Measure actual recognition accuracy, latency and memory under low light and poor camera quality. Cloud results are not proof of physical-device performance. The app remains a research preview until independent fluent signer testing meets an agreed release threshold.
5. Keep the research label visible and do not collect or transmit camera data.

Serving this app costs no AI API fees. Hosting and bandwidth depend on the chosen provider's terms. Do not activate a paid hosting plan without approval.

## Owner-private research preview
Open https://signbridge-test-preview.tranquilorbit64.chatgpt.site from the owner account. Deployment and private access were verified; all 14 requested runtime assets were byte-identical. The host modifies its HTML shell and does not apply the optional custom HTTP headers; the app meta CSP remains. Use the local server or a controlled static HTTPS host with the specified security headers for stricter production deployment.
