# Third-Party Licenses & Attributions

Friday adapts minimal, local-only patterns from the following open-source projects (no cloud SDKs, telemetry, or upstream packages are installed directly).

## 1. browser-use (MIT License)
- **Repository:** `https://github.com/browser-use/browser-use`
- **Inspected commit:** `68dd14f0b5203a086dac0f50acee6b3322e4bd7f`
- **Adapted local-only modules:** `repl/network_idle.py`, `ax.py`, `repl/page_info.py`, `domains.py`, `agent/prompt.py`, `agent/judge.py` (upstream `repl/captcha.py` is cloud-only and was NOT copied; Friday uses an original local DOM/AXTree CAPTCHA detector).
- **License text:**

```text
MIT License

Copyright (c) 2024 Gregor Zunic

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. Obscura (Apache License 2.0)
- **Repository:** `https://github.com/h4ckf0r0day/obscura`
- **Inspected commit:** `508d54ebe01904df040f5952761a2c1b672dff4a`
- **Prebuilt Windows stealth binary release:** `v0.2.9` (`obscura-x86_64-windows-stealth.zip`, optional local binary not bundled in this repo)
- **Usage:** Invoked optionally as a local subprocess via `obscura_bridge.py` (`fetch --stealth --dump markdown`) or registered as a local `stdio` MCP server (`obscura.exe mcp --stealth`).
- **License:** Apache License, Version 2.0 (`http://www.apache.org/licenses/LICENSE-2.0`).

## 3. OpenUltron / OpenJarvis (Apache License 2.0)
- **Archive inspected:** `OpenUltron-main.zip` (read-only)
- **Copyright:** `Copyright 2025 The OpenJarvis Authors`
- **Adapted patterns:** SSRF validation & redirect blocking (`security_core/ssrf.py`), split-lock deadlock-free MCP client/transport lifecycle (`mcp_client.py`), redaction, and prompt-injection scanning (`security_core/`).
- **License:** Apache License, Version 2.0 (`http://www.apache.org/licenses/LICENSE-2.0`).
