# Third-Party Notices

This project adapts and re-implements selected pure-Python security, reliability, and context-slicing modules originally published under the Apache License, Version 2.0.

## codeWithNitish01 / OpenUltron (Apache License 2.0)

- Upstream repository: `https://github.com/codeWithNitish01/OpenUltron`
- License: Apache License, Version 2.0 (`LICENSE` in upstream distribution)
- Adapted modules (re-implemented as standalone pure-Python stdlib utilities decoupled from `ultron.*`):
  - `security_core/redactor.py` — inspired by `src/ultron/server/ultron_safety.py` (pre-cloud secret/OTP/Luhn-card/environment redaction and bounded SQLite action audit logging)
  - `security_core/injection_scanner.py` — inspired by `src/ultron/security/injection_scanner.py` (prompt-injection scanning on untrusted external content)
  - `security_core/ssrf.py` — inspired by `src/ultron/security/ssrf.py` (IPv4/IPv6/CGNAT/disguised-IPv4/cloud-metadata SSRF blocking with strict `http`/`https` scheme and redirect validation)
  - `security_core/file_policy.py` — inspired by `src/ultron/security/file_policy.py` (sensitive credential file policy enforcement)
  - `loop_guard.py` — inspired by `src/ultron/agents/loop_guard.py` (SHA-256 identical-call limit, A-B-A-B ping-pong cycle detection, poll budget, and context-overflow compression)
  - `knowledge_core/rlm_slicer.py` — inspired by `src/ultron/agents/rlm.py` and `src/ultron/agents/rlm_repl.py` (hardened with Friday's deterministic AST `knowledge_core/code_firewall.py`)
  - `skills/research_skill.py` & NVIDIA NIM provider integration in `conversation_engine.py` — inspired by `src/ultron/tools/web_search.py`, `src/ultron/agents/research_loop.py`, and `src/ultron/engine/nim.py`

## The OpenJarvis Authors / Stanford Hazy Research & Scaling Intelligence Lab

Per OpenUltron's upstream `NOTICE` file, OpenUltron incorporates ideas and security components from **OpenJarvis** (Copyright The OpenJarvis Authors, Stanford Hazy Research & Scaling Intelligence Lab; `arXiv:2605.17172`), distributed under the Apache License, Version 2.0.
