# Security and privacy
- Never send video, audio, text or landmark data to a server. No microphone access. Camera access requires explicit permission; stop releases tracks, including on page hide.
- Strict same-origin CSP (server and page), no external script/CDN, no eval apart from WebAssembly compilation, no iframe embedding on the local server, no cross-origin assets, no referrer or inline scripts/styles. Static HTTPS hosting should replicate the headers in serve.py.
- No server upload or write API; HTTP server binds 127.0.0.1 only, rejects foreign Host headers and assets resolving outside the public directory. Never expose Python development server directly to the Internet. Production static hosting: HTTPS, no writable server, same-origin headers, no external analytics, appropriate permissions policy and host configuration.
- Local preferences/example storage is origin-scoped browser localStorage, not encrypted; someone with access to the browser profile may access that data. Do not store sensitive sign labels, use a trusted device, and delete examples in Settings. Outputs are in memory only.
- Native text-to-speech accepts only browser-reported local voices. Copy action is explicit. Never load an untrusted third-party model pack or executable.
- Browser camera permission can be revoked through site settings. Offline cache contains only app resources; no frames are cached.
- This is a research prototype, not a security-audited or medically certified product. Review dependencies and update security-sensitive browser/WASM runtime before production use.
