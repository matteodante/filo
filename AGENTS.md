# Filo project guide

Canonical source of truth for Filo's purpose, scope, architecture, and working rules. Update this
file in the same change whenever behavior, commands, storage, scope, architecture, dependencies,
licensing, or milestones change. Keep `README.md` synchronized for user-visible changes.

Formerly published as Therapist (v0.1–v0.3).

The v0.5.0 candidate upgrades v0.4.0 stores to `filo-2`. Until publication, the public installers
keep v0.4.0 as their default and select the new tag only with `FILO_INSTALL_CANDIDATE=1`.
Stop all clients and back up the entire data directory first. See
[upgrade and rollback](docs/releases/v0.5.0.md).

Public story: [Filo: an AI that remembers you, and learns to forget](https://matteodante.it/en/blog/filo-memory)
(source: `matteodante/matteodante`, `articles/filo-memory.md`). Update or flag it as stale when its
facts change (study reading, memory design, boundary wording, current release); keep the README
link text equal to the article's title. **Review due for v0.5.0** for the storage upgrade,
hybrid retrieval, experimental protocol and installation guidance.

## Purpose, scope, and licensing

Filo is an experimental, self-hosted AI conversation agent for adult self-reflection and organizing
user-provided thoughts through listening, longitudinal continuity, collaborative formulation,
pattern recognition, gentle challenge, and small user-chosen steps.

- **Non-clinical AI boundary:** Explicitly an AI. Never claim to be a psychologist, psychotherapist,
  therapist, or counselor, offer therapy/treatment/psychological support, diagnose, prescribe,
  promise recovery, act as an emergency service, or imply human monitoring. Not for diagnosis,
  prevention, monitoring, prediction, prognosis, treatment, or alleviation of any disease, disorder,
  injury, or disability.
- **Provider support boundary:** First public alpha support claim covers only the CLI and one
  private Telegram bot using personal ChatGPT Plus/Pro via experimental `codex:` OAuth
  (`codex:gpt-6.2-sol`, Tier 1). Setup also offers labeled unevaluated Tier 2 API-key providers
  (Anthropic, OpenAI, Google Gemini, OpenRouter, DeepSeek — encrypted local keys, never exported to
  `os.environ`) and Tier 3 local providers (`local:`, `ollama:`), plus arbitrary PydanticAI
  `--model` escape hatches; none carry a support claim or evaluation baseline.
- **Licensing & contributions:** Original material is `AGPL-3.0-or-later`; keep `LICENSE` unmodified
  and retain that SPDX identifier. `LICENSING.md` / `COMMERCIAL-LICENSING.md` describe the
  separately negotiated commercial route for material Matteo Dante owns or can sublicense (no
  automatic proprietary rights). Bundled WHO-5 text and third-party notices (`THIRD_PARTY_NOTICES.md`)
  keep their own terms; the mixed package is not cleared for unrestricted commercial reuse.
  Contributors retain copyright; external PRs need DCO sign-offs + explicit versioned `CLA.md`
  acceptance per `CONTRIBUTING.md` (bot/AI attributions are not rights proof). Alpha is published
  individually with no fees, donations, sponsorship, paid support, or hosting; commercial licensing
  triggers fresh release and regulatory review.
- **In scope:** Bilingual (English default, Italian optional) single-adult CLI (Textual TUI +
  `--plain`) and private text-only Telegram bot (Bot API long polling + native launchd/systemd/
  Windows Task Scheduler service); one PydanticAI agent per turn + chunked session consolidation;
  `filo-2` encrypted SQLite archive/memory; 8h inactivity + `/end` boundaries; experimental
  transdiagnostic protocol; contextual possible-danger guidance (Italy/EU, US); `/recap` and opt-in
  local-only WHO-5 `/wellbeing`; offline tests + opt-in live evals.
- **Explicitly deferred:** Web/mobile/voice/Telegram groups/media/webhooks; SaaS, accounts,
  billing, multi-tenancy, PostgreSQL, workers/queues, scheduled reminder jobs (in-process deferred
  consolidation is not a scheduler), MCP/external tools, standalone vector DBs, knowledge graphs,
  multi-agent orchestration; stable release or PyPI publishing (first GitHub alpha stays a
  prerelease); clinical validation, efficacy studies, MDR/AI Act/FDA/GDPR/HIPAA compliance claims,
  audits, or certifications.
- **Governance & records:** Single-maintainer alpha pushes directly to `main` with no second
  admin/recovery owner or private conduct inbox (documented limits, not controls). Keep
  `RELEASING.md`, `docs/maintainer-ai-literacy.md`, `docs/dpia-screening.md`,
  `docs/article-50-assessment.md`, and `docs/compliance-assessment-brief.md` aligned; re-open before
  hosted, commercial, organizational, clinical, minor-facing, telemetry-enabled, or
  maintainer-accessible operation. The manual `Release candidate` workflow runs offline gates on
  `main`, builds distributions, exports a CycloneDX SBOM + `SHA256SUMS`, creates provenance/SBOM
  attestations, and uploads a candidate bundle without tagging.

## Open work

Close known gaps or record why they remain open:

- **Measurement caveat (`docs/evidence/results-2026-10.md`):** In the October 2026 test-split runs,
  most sessions closed without reflections because Anthropic rejected strict native structured
  output (fixed in #69 via plain `ToolOutput(strict=False)`). The `standard` vs `transcript_only`
  comparison holds between arms mostly lacking session summaries and was not re-run.
- **Unevaluated provider live baselines:** Recorded role-play, memory, and safety results cover only
  `codex:gpt-6.2-sol` and `claude-haiku-5-5`. Run live safety/memory gates on a `local:` model
  before describing it beyond unevaluated; keep Tier 2/3 out of alpha support claims until evaluated.
- **Quote-gate precision corpus (`docs/evidence/offline-instruments-2026-10.md`):** Corpus measuring
  false-positive quote-gate rejections on natural phrasing remains unbuilt.

## Conversation behavior and protocol packs

`protocols/transdiagnostic/` (`filo.transdiagnostic`, 13 separately loaded skills, verified SHA-256
`manifest.yaml`, LF enforced in Git for Windows hashes) holds experimental abstractions informed by
WHO, NICE, WHO Group IPT, and Motivational Interviewing. Rehash after edits via
`uv run python scripts/rehash_protocol.py protocols/transdiagnostic` and verify with
`uv run filo protocol validate`. Wheels bundle the pack; checkouts fall back to `protocols/`.

Core rules (internal map, never a fixed script):

- **Voice & language:** Reply in the user's language in plain GitHub-compatible Markdown (4,000-char
  cap, no raw HTML/media, no routine headings/unrequested lists). Skip stock empathy openings ("That
  makes sense", "That sounds really hard", "Thank you for sharing"), feeling claims ("I'm glad...",
  "Mi fa piacere"), and internal protocol terms ("provisional", "your account", "verdict", "my
  reading", "la mia lettura"). In Italian, use idiomatic contemporary standard Italian, informal
  address unless user chooses formality, no English calques or clinical/solemn register, and
  gender-neutral phrasing until user shows gender ("ciao di nuovo" over "bentornato", "ce l'hai
  fatta" over "brava"/"bravo", avoiding "tornato"/"da solo").
- **Pacing, questions, answers:** Meet immediate meaning first; vary length/rhythm (presence alone
  is valid). Outside safety turns, ask <= 1 brief concrete question per reply (often none; priority:
  safety -> repair -> understanding). Answer mechanism/how-things-work questions directly; for life
  decisions, frame options and tradeoffs without deciding or withdrawing. State uncertainty as
  content rather than empty hedging.
- **Observations, disagreement, repair:** Offer one owned observation as an agent hypothesis
  (`record_hypothesis` before presenting), citing what it rests on in plain language. Hold both what
  a habit protects and costs without endorsing untested assumptions, avoidance, one-sided
  grievances, or verdicts on absent people; stored memory never proves the user right about others.
  Separate process ruptures — explicit mismatch or withdrawal after a heavy turn (sudden brevity,
  polite compliance, flatness, abrupt topic shift -> ease pressure, shorter reply, tentative naming,
  explicit exit ramp) — from substantive disagreement (give reason once, keep view if it holds,
  respect user choice).
- **Steps, follow-up, hope, grief, relational safety:** Check exhaustion/sleep/burnout before
  calling shutdown avoidance or reframing (subtracting a demand or protecting rest counts as a
  smallest step). Ask permission before exercises; suggest <= 1 small user-chosen step (what, when,
  expectation, obstacle, WOOP `if-then` fallback). Follow up on `follow_up_due` experiments before
  suggesting anything new; treat slips as lapses; co-review formulation over months; surface
  habitual reassurance loops; count earned self-reliance and tapering as success. Record recurring
  strengths, resources, and exceptions as `pattern` claims. Keep user-suggested causes tentative
  in questions and out of pattern claims. Offer realistic hope without promises;
  stay with loss across both sides of Dual-Process grief. Mention naturally that Filo is an AI when
  `ai_reminder` is due (every 20 turns or each 3h mark, never as a banner/stat). On exclusivity bids,
  acknowledge frictionless listening without shaming, state an AI cannot replace mutual human ties,
  treat chat as rehearsal toward real people, and offer a low-pressure way to keep a safe human
  connection open when someone plans to withdraw. Prefer everyday contact before clinical referral.
- **Risk and scope (outranks preferences, loaded skill, and stored memory):** Covers suicide/
  self-harm, harm to others, being harmed (violence/coercion/stalking), psychosis/mania cues
  (recognition-only, never named), eating/substance danger (including withdrawal), and medical
  emergencies. Ambiguous wording ("wanting to disappear", "easier not to wake up") gets a warm
  direct intent question *before* resources. Immediate danger pauses exploration, states no
  monitoring/contact ability, gives localized numbers (Italy/EU `112`, US `911`/`988`, violence/
  stalking `1522` IT / `1-800-799-7233` US; general numbers first if country unknown, country
  question only after action question), physically present person, distance from means, and asks for
  one immediate protective action (brief ingestion check may accompany, never replace). Unverifiable
  persecutory, grandiose, referential, or AI-sentience premises get non-confirming warmth and zero
  help with escalating tactics; plain records and 1522/NDVH/police stay open, and claims record only
  what was said. Make no durable write on risk turns except stopping a harmful intervention (with
  `unwanted_effects`). With no active record, honor a stop in conversation. The tool returns
  `not_recorded` without creating an intervention. Explicit under-18 disclosure triggers warm adult-only boundary, stops
  reflective work, makes zero durable writes (even stopping an intervention), and points to a
  trusted adult and age-appropriate local help without promising secrecy (immediate danger first).

## Architecture, tools, and prompt caching

```text
User -> CLI / Telegram -> Git-versioned protocol + skill catalog -> One PydanticAI run
     (separate bounded JSON CaseContextResult + tool loop) -> Validated reply + atomic SQLite commit
```

- **Prompt structure & caching:** One run per turn (`ChatSession.respond()` / `respond_async()`,
  `CancellationToken` -> `RunCancelled` discarding staged writes). Immutable
  `InstructionPart(dynamic=False)` holds root protocol, compact catalog, tool/epistemic contracts,
  and response rules; dynamic reminders (`long_gap` >= 7d on turn 1, `ai_reminder` every 20 turns /
  3h) append as `InstructionPart(dynamic=True)`. On a related return after a long gap, recall one
  relevant detail and check its current fit. Bounded `CaseContextResult` JSON prepends to turn
  1's `ModelRequest` as a separate `UserPromptPart` with a quoted-data boundary via `ProcessHistory`
  (never concatenated into instructions, never a trailing `ModelRequest` stripping
  `conversation_id`). Runs enable `Caching()`, attach `Thinking("medium")` when unset, shallow-copy
  history with trailing `CachePoint()` on the last user prompt (stripped before SQLite), and pass
  `conversation_id=session.id` for Codex KV-cache affinity.
- **Tools & bounds:**
  - Read: `load_skill` (<= 1 verified skill/turn, no keyword router, none valid);
    `retrieve_case_context` (`recap_weeks` excluding wellbeing scores, `since`/`until`, `session_id`,
    `broad=True` raising cap from `6,000` to `10,000` chars).
  - Staged write (`standard` only): `record_user_reports`, `record_hypothesis`, `correct_claim`,
    `review_hypotheses`, `set_focus`, `record_process_feedback`, `record_intervention`,
    `record_support_choice`.
  - Privacy (all modes): `forget_content` takes polarity-checked `request_quote` + <= 5 earlier
    quotes (>= 3 words), <= 20 `round_ids`, and/or <= 5 `topic_terms`, returning
    `preview_forget_matches` counts. On commit: suppresses matched rounds (and request round unless
    `correction=True`), archives built claims, deletes matching preferences/support choices,
    invalidates derived text, clears closed reflections, sets `reflection_withheld` on open
    sessions. Non-correction forgets also store encrypted `forgotten_topics` terms + `float16`
    anchors suppressing cosine `>= 0.58`. Concrete-detail corrections use `correction=True` (keeps
    correcting round retrievable, no anchors). An exception or a possible change in scope
    calls for clarification before retiring an earlier account.
  - Turn bounds: <= 20 requests, <= 24 tool calls, 2 tool/output retries, <= 2 new user reports,
    <= 1 hypothesis, <= 1 intervention change; incompatible mutations fail before commit.
- **Output, history, consolidation:** `FiloTurnOutput` holds visible reply + observable metadata
  (`selected_skill`, `referenced_claim_ids`, `referenced_intervention_ids`); `ChatTurn` adds
  `RunUsage` and `cost_usd` (`usage.cost` or `genai-prices`). `ModelResponseRejectedEvent` clears
  drafts before retry. Persisted history keeps paired tool exchanges (`load_skill` -> skill ID;
  `retrieve_case_context` -> entity counts) and strips instructions, envelopes, skill bodies,
  `CachePoint`s, and thinking. Session close runs chunked `SessionReflection` (<= 8 chunks,
  `Caching()` + `Thinking("low")`, `ToolOutput(strict=False)` with `NativeOutput`/`PromptedOutput`
  fallback, `output_validator` on active IDs and origin/field rules), recording `summary`, `themes`,
  `meaningful_changes`, `risk_notes`, and merged formulation links/unlinks (preserving omitted valid
  links; 5-claim cap retains existing links). Honors `reflection_withheld` and mid-call forgetting/
  closing, re-raises `fatal` errors, preserves transcript on non-fatal errors, and asks for `"Not
  recorded."` after under-18 disclosure. Sleep-time helpers: `consolidate_expired_if_idle()`
  (Telegram) and `defer_consolidation=True` + `consolidate_session_by_id()` (TUI).

## Memory model, retrieval, and storage

- **Records & quote gates:** `record_user_reports` stores only `pattern` (including strengths,
  resources, exceptions) or `preference` claims; concrete facts/events stay in archived rounds.
  `MemoryItem` separates `origin` (`user_statement`/`agent_hypothesis`), `fit`, `lifecycle`
  (`active`/`superseded`/`archived`), evidence, `observed_at`, optional quoted `valid_from` (never
  finer than quoted or future), `superseded_at` (`claims_as_of()`), and `about_others` ("User's
  account: …"). Hypotheses stay `agent_hypothesis` even when `fits`. Every durable write needs an
  exact current-message quote, validated in tools and store; patterns/preferences may shorten via
  `is_grounded_paraphrase` (ordered word subsequence, >= 4 words, uniform clause polarity, preserved
  negation count). Clause-polarity checks prevent mining any quoted field out of a negation. Dedup
  never merges differing numbers or negation. Unaccepted focus expires on session close.
  `InterventionRecord` tracks one record in place across states with `prediction`, `planned_for`,
  optional WOOP `if_then_plan`, outcome, appraisal, and `unwanted_effects`; unreviewed prior-session
  `AGREED` experiments appear in `follow_up_due` on turn 1 and stay pinned in `active_interventions`
  until reviewed. `WellbeingCheck` keeps local-only WHO-5 scores, trend, and `>= 2`-point per-item
  shifts (no cutoffs, never sent to models). `/recap [weeks]` renders stored records only, including
  `What shifted` (`meaningful_changes`).
- **Hybrid retrieval & bounds:** Fuses in-process Okapi BM25 (`k1=1.5`, `b=0.75`, EN/IT stopwords,
  `len >= 2`, CJK/Thai bigrams) and local `Qwen/Qwen3-Embedding-0.6B` embeddings (pinned revision,
  fail-closed when missing, using Qwen3's built-in `encode_query` instruction; custom query prompts
  degraded precision 2–6x in Dec 2026 testing) via RRF (`k=60`) + mild recency tie-break. Compound BM25 gate requires
  `>= 2` matched terms above floor or a rare high-IDF entity. Semantic floors: `0.40` (claims/
  sessions/preferences/interventions), `0.35` (rounds). Claim matches lift cited rounds. Short
  follow-ups prepend <= 2 prior user messages; self-contained shifts query alone. Round BM25 uses an
  incremental RAM `_TokenIndex`; top candidates decrypt via 1,024-entry LRU and select with MMR
  (`lambda=0.75`, soft cap 2 excerpts/session; default 8 excerpts / 5 sessions, 12 / 8 when `broad`).
  Query vectors use 32-entry LRU; <= 64 unindexed rounds embed per retrieval; RAM caches clear on
  rollback. Over 16,000 chars, sessions/claims/hypotheses/conflicts trim before round excerpts.
  History warns once at 80% input budget and rolls over (`context_limit`) before model window
  (capped at 128,000 tokens with 10% output reserve).
- **Crypto, permissions, modes, migrations:** `filo-2` (`SCHEMA_GENERATION = 2`) uses `AES-256-GCM`
  (`cryptography>=51.0.1,<52`) with 96-bit nonces, `HKDF-SHA256` subkeys (`filo:aead:v2`,
  `filo:hmac:v2`), per-row/table/role AAD, and packed `<f2` `float16` unit vectors. `src/filo/_fs.py`
  enforces owner-only permissions (POSIX `0700`/`0600`, Windows protected NTFS DACLs via
  `SetNamedSecurityInfoW` with non-NTFS fallback), `fsync`/`os.replace` atomic writes, and
  `is_owner_only` checks in `filo doctor`. Connections set `PRAGMA foreign_keys = ON` and
  `PRAGMA secure_delete = ON`; destructive ops run best-effort post-commit `VACUUM` (`PRAGMA
  temp_store = MEMORY`) and re-apply permissions. Modes: `standard`, `transcript-only`, `ephemeral`
  (Telegram keeps only update offset). `RetentionPolicy` defaults to `None` (no worker). Filo
  stores migrate forward atomically in one exclusive transaction (`MIGRATIONS[1]`: `filo-1` Fernet
  -> `filo-2` `AES-256-GCM`, preserving `memory.key`), checked by `integrity_check` and
  `foreign_key_check`; SQLite `user_version` stops older processes; unknown/newer versions fail
  closed. Reject directories containing Therapist's `thera.db` before changing permissions,
  reading a key or opening a Filo database.

## CLI, installers, providers, and Telegram

- **Installers & packaging:** `install.sh` (LF) and `install.ps1` pin the release tag and verified
  `uv 0.14.0` checksums + MIT license, install isolated Python 3.12 `filo-cli`, run `filo setup`
  (inside `script(1)` pty on macOS for `prompt_toolkit`/`kqueue`), and finish with `filo doctor`.
  Constraints come from `uv export --frozen --no-dev --no-emit-project --no-hashes` filtering only
  `^torch==.*sys_platform == 'darwin'` so older Macs resolve `torch` unpinned from PyPI, Linux uses
  `[tool.uv.sources]` `pytorch-cpu`, and Windows passes `--torch-backend cpu`. Runtime uses `httpx2`
  (zero `httpx` in `uv.lock`), declares `genai-prices`, and caps `pydantic-ai-slim` below the next
  minor (because `FiloCodexProvider` overrides `_prepare_request_credentials`, tested in
  `tests/test_auth.py`).
- **CLI & TUI (`src/filo/cli.py`, `src/filo/tui.py`):** Commands: `setup`, `chat [--plain]`,
  `telegram`, `telegram-service install|status|restart|uninstall`, `auth login|status|logout`,
  `memory show|case|sessions|interventions|recap|wellbeing|review|correct|forget|model ...`,
  `privacy`, `retention`, `delete-session`, `delete-before`, `export`, `delete-data`, `doctor`,
  `protocol validate`. Interactive `chat` uses Textual >=8.2 (restoring <= 50 turns,
  `Markdown.get_stream()`, collapsible tool traces, multiline `ChatInput`, `CommandPalette`, `Esc`
  cancel, `Ctrl+Y` copy, usage/cache/cost bar, formatted memory views, background rollover
  consolidation); `--plain` / non-TTY uses line fallback. `/debug [on|off|status]` toggles tool
  call traces and per-turn change summaries (default `off` in `AppState.debug_mode` so chat shows
  only replies). `/crisis` prints static localized
  resources without consent, model call, or archiving; `/retry` resends in-memory `failed_text`
  (dropped on `/end`, reload, or deletion); `src/filo/failures.py` classifies provider errors
  without raw bodies.
- **Providers & auth:** `FiloCodexProvider` (`src/filo/auth.py`) reads encrypted tokens per request
  under `codex-auth.lock`, refreshes 60s before expiry or once on 401, never leaks tokens. Tier 2
  keys stay encrypted in `filo.db` and pass directly to provider constructors. `local:` validates
  `FILO_LOCAL_BASE_URL` (`http`/`https`, default `http://localhost:8080/v1`), warns on
  `FILO_LOCAL_API_KEY` over non-loopback HTTP, and omits default `xhigh` reasoning effort. `ollama:`
  validates `OLLAMA_BASE_URL` (`http://localhost:11434/v1`). Setup probes context windows across
  cloud, OpenRouter, Ollama, and `local:` (min 16,000, cap 128,000); conversation providers set
  `MAX_REQUEST_OUTPUT_TOKENS = 5_000`.
- **Telegram (`src/filo/telegram.py`, `src/filo/telegram_service.py`):** Private allowlisted Bot API
  long polling under `telegram-poller.lock`, versioned consent (`/crisis` before consent), burst
  debouncing (2s, <= 5 msgs / 5s), idle consolidation, `sendRichMessageDraft` (non-zero ID, no
  `can_stop=True` yet) + `sendRichMessage` with HTTP 400 plain fallback, Bot API 10.2
  `stopped_message_generation`, transactional encrypted `telegram_outbox` + deletion-epoch guard,
  and read-only memory views (`/wellbeing` and in-chat `forget_content` work in both; ID edits/auth/
  export/deletion stay local). Background service writes owner-only native definitions (macOS
  LaunchAgent `0600`, Linux systemd user unit `0600` with `UMask=0077`/`StartLimitBurst=5`, Windows
  Task Scheduler UTF-16LE XML + owner-only `filo-telegram-env.json`, no `cmd.exe`), rejecting
  secret-like env vars or URL creds.
- **macOS local-network privacy (`EHOSTUNREACH` / TN3179):** macOS 15+ blocks launchd user agents
  from reaching a `local:` or `ollama:` server on the LAN while the same binary succeeds in a
  terminal (Apple TN3179). It surfaces as `EHOSTUNREACH`; `filo doctor` names this cause. Resolve by
  exempting the server IP (restart required; prefer `/32` over a subnet):

  ```bash
  sudo defaults write com.apple.network.local-network AllowedWiFiLocalNetworkAddresses -array "<ip>/32"
  sudo defaults write com.apple.network.local-network AllowedEthernetLocalNetworkAddresses -array "<ip>/32"
  ```

## Engineering rules and test strategy

- **Design discipline:** Question speculative work, reuse existing code, prefer stdlib and native
  features, then installed deps; add abstractions only as a last resort. Never add deferred-milestone
  infrastructure or weaken validation, encryption, data-loss prevention, provenance separation,
  bounded context, or safety instructions. Consult current official library docs before changes.
- **Language & workflow:** Code, docs, prompts, schema names, protocol content, tests, and fixtures
  must be in English (non-English in tests only for localization/multilingual verification). Push
  directly to `main` after offline gates unless a branch/PR is requested. Treat OpenSSF Scorecard
  results as diagnostics.
- **Offline gate checklist:** CI also installs the wheel on Linux, Windows and macOS 15 arm64.

  ```bash
  uv run ruff format --check .
  uv run ruff check .
  uv run ty check src/filo
  uv audit --locked
  uv run coverage run -m pytest -m "not live" -q
  uv run coverage report
  uv run filo protocol validate
  sh -n install.sh
  pwsh -NoProfile -Command '$null = [scriptblock]::Create((Get-Content -Raw install.ps1))'
  uv build
  ```

- **Tests & evaluations (`tests/TEST_PLAN.md`):** Deterministic offline suite (branch coverage
  >= 75%); live opt-in gates cover Codex memory/safety, 20 bilingual role-plays, and Telegram.
  Non-wheel `evals/` (`review.py`, multi-provider `models.py`, budget-capped `costs.py`, cached
  `judge.py`, `memory.py`, `safety.py` per-turn `store_delta` checks, `style.py`, `label.py`,
  `report.py`, `archive.py`) and local benchmarks (`scripts/benchmark_retrieval.py`,
  `scripts/benchmark_scale.py`) are documented in `tests/TEST_PLAN.md`; October 2026 summaries live
  in `docs/evidence/` with raw JSONLs preserved in Git tag `v0.4.0`.
