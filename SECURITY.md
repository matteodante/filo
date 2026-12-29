# Security policy

## Supported versions

Only the latest revision of the default branch is supported. The project is experimental and has
not received a formal security or clinical audit.

## Reporting a vulnerability

Do not open a public issue. Use
[GitHub private vulnerability reporting](https://github.com/matteodante/filo/security/advisories/new)
and include the affected version, environment, reproduction steps, and expected impact.

Do not include access tokens, real conversations, or other sensitive personal data. Use synthetic
examples and redact secrets. Reports about an immediate personal or medical emergency are outside
this process; contact local emergency services instead.

The maintainer will acknowledge reports and coordinate validation, remediation, and disclosure on a
best-effort basis. This experimental project does not promise a response or release deadline. Please
do not disclose an unpatched vulnerability publicly before coordinated disclosure is complete.

## In scope

- loss, corruption, or unintended disclosure of encrypted application data;
- authentication, authorization, Telegram allowlist, or secret-storage bypasses;
- prompt or tool paths that bypass persisted-memory validation or user consent;
- installer, update, dependency, or release supply-chain compromise.

Model quality, general feature requests, and non-reproducible clinical claims are not security
vulnerabilities. Report reproducible behavioral or safety failures through the dedicated issue form
using synthetic data only.

## Local storage and cryptographic controls

- **Authenticated encryption (`filo-2`):** Local SQLite payloads use `AES-256-GCM`
  (`cryptography>=51.0.1`) with random 96-bit nonces and two domain-separated 32-byte subkeys
  derived from `memory.key` via `HKDF-SHA256` (`filo:aead:v2` for payload encryption and
  `filo:hmac:v2` for `semantic_index` content hashes). Each ciphertext binds canonical Associated
  Authenticated Data (AAD) covering its table, primary key, and (for `messages`) role, rejecting
  tampering and cross-row or cross-table ciphertext swaps. Older `filo-1` Fernet stores upgrade
  atomically in place within a single verified transaction preserving `memory.key`.
- **Owner-only permissions and atomic writes (`src/filo/_fs.py`):** Sensitive files and directories
  (`~/.filo`, `memory.key`, `filo.db`, `filo export --output`, lock files, and background service
  files including Windows `filo-telegram-env.json`) are restricted to the local owner via
  `filo._fs.restrict_owner_only` using POSIX `0o700`/`0o600` modes and native Windows protected
  NTFS DACLs (`D:P(A;OICI;FA;;;<user-sid>)(A;OICI;FA;;;SY)` built from the current user's SID with
  an `OW` fallback if SID lookup fails, falling back safely on non-NTFS volumes). `memory.key`,
  `filo export --output`, and service files use restricted temporary files with `fsync` and atomic
  `os.replace` (`filo.db` and lock files receive owner-only permissions directly), and key creation
  resolves concurrent races without truncating an existing key. Linux `systemd` user units
  additionally enforce `UMask=0077`.
- **Forensic deletion hygiene:** Every SQLite connection enables `PRAGMA secure_delete = ON`, and
  destructive operations (`delete-data`, `delete-session`, `delete-before`, wellbeing check
  deletion, secret removal, and `retention apply` when it changes any record) trigger a best-effort
  post-commit `VACUUM` with `PRAGMA temp_store = MEMORY` followed by re-applying owner-only
  permissions on `filo.db`. This clears SQLite freeblocks and freelist pages, subject to OS,
  filesystem copy-on-write, and SSD wear-leveling limits.

## Agentic security controls (OWASP Agentic Top 10)

The codebase enforces targeted mitigations against key risks in the OWASP Top 10 for Agentic
Applications (2025/2026):

- **ASI02 (Tool Misuse and Exploitation):** `FILO_LOCAL_BASE_URL` and `OLLAMA_BASE_URL` are
  restricted to `http://` and `https://` schemes (rejecting `file://` and other URI schemes), and
  Filo warns on stderr if `FILO_LOCAL_API_KEY` is configured against a non-loopback cleartext
  `http://` endpoint. Protocol packs enforce path-traversal checks and SHA-256 hash verification,
  tool calls are capped per turn (max 20 model requests and 24 tool calls), and memory write and
  forgetting tools enforce exact-quote and polarity gates before committing.
- **ASI03 (Identity and Privilege Abuse):** Stored provider API keys are encrypted locally and
  passed directly to provider constructors rather than exported to `os.environ` (keeping them out
  of child-process environments). Background service installers (`src/filo/telegram_service.py`)
  reject secret-like environment variable names (and values carrying URL credentials or
  query-string secrets) so credentials are never written to plaintext service definitions. Turn
  failure classification (`src/filo/failures.py`) is provider-aware and never echoes raw provider
  error bodies; OAuth token refresh (`src/filo/auth.py`) and Telegram (`src/filo/telegram.py`) use
  pooled `httpx2.Client` transports (device-code login and code exchange use a per-login client
  with the same `User-Agent`) that redact bot tokens and URLs and discard raw response bodies from
  exceptions.
- **ASI09 / ASI10 (Human-Agent Trust Exploitation and Rogue Agents):** Static protocol instructions
  are isolated from longitudinal memory, which is serialized in a separately labelled quoted-data
  JSON envelope; tool actions are surfaced visibly to the user; and users can abort an in-flight
  turn mid-generation via `Escape` / `CancellationToken` in the terminal UI (the turn's staged
  writes are discarded; session start or rollover done before the run is kept). Telegram also
  handles incoming Bot API 10.2 `stopped_message_generation` updates gracefully (omitting
  `can_stop=True` on drafts until concurrent stop cancellation is wired).

## Supply-chain hardening

- **Verified installer bootstrap:** `install.sh` and `install.ps1` pin `uv 0.14.0` and verify the
  SHA-256 of the upstream checksum manifest, platform archive, and license file before executing
  `uv`, then install Filo against constraints exported from `uv.lock`.
- **Automated dependency auditing:** CI and release-candidate workflows run `uv audit --locked`
  against locked dependencies, and pull requests run GitHub dependency review.
- **Pinned workflows and provenance:** All GitHub Actions across `.github/workflows/` are pinned to
  immutable commit SHAs. The repository runs OpenSSF Scorecard, and the manual release-candidate
  workflow emits a CycloneDX 1.5 runtime SBOM, `SHA256SUMS`, and GitHub build provenance and SBOM
  attestations.
