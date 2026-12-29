# Privacy and data flow

This notice describes the self-hosted experimental alpha. It is not a claim of regulatory
compliance.

## Identity, purpose, and operator

Filo is an AI for adults privately organizing and reflecting on user-provided thoughts. It is
not a human, psychologist, psychotherapist, clinical service, emergency service, or human-monitored
channel. It does not diagnose or prescribe, and its output can be wrong.

Matteo Dante publishes the free, non-commercial source code as an individual. The person installing
it operates the single-user instance and chooses the provider and Telegram bot. Normal application
use does not send conversations, memory, or credentials to the repository maintainer.

## Local storage

By default `~/.filo/filo.db` holds encrypted payloads for configuration, credentials, transcripts,
successful model history, sessions, claims and evidence, case formulation, process preferences,
interventions and unwanted effects, support choices, optional WHO-5 wellbeing checks, encrypted
forgotten-topic tombstones, and the derived semantic index. Wellbeing checks are recorded only when
you send them, are exported and deleted with the rest of your data, follow the raw-message
retention limit, and are not kept in transcript-only mode. Scores are never sent to the model
provider: the recap the model can request leaves them out. A check recorded through Telegram passes
through Telegram like any message.

In the `filo-2` store format, encrypted payloads use `AES-256-GCM` authenticated encryption
(`cryptography>=51.0.1`) with fresh random 96-bit nonces and two domain-separated 32-byte subkeys
derived from `~/.filo/memory.key` via `HKDF-SHA256` (one for AEAD encryption and one for keyed
HMAC-SHA256 content hashes in the semantic index). Every encrypted payload is bound via Associated
Authenticated Data (AAD) to its table, primary key, and—for `messages`—message role, preventing
silent ciphertext relocation across rows, tables, or roles.

Owner-only filesystem permissions are applied across operating systems: POSIX `0o700` on
directories and `0o600` on files, and native Windows protected NTFS owner-only DACLs (inheritance
disabled, Full Access only to the current user's SID—falling back to Owner Rights if SID lookup
fails—and LocalSystem, with a safe fallback on non-NTFS volumes). These restrictions cover
`~/.filo` (or `--data-dir`), `memory.key`, `filo.db`, `filo export --output`, process lock files,
and background service files (including Windows `filo-telegram-env.json`; Linux `systemd` user
units also run with `UMask=0077`).

Provider API keys (OpenAI, Anthropic, Google, OpenRouter, DeepSeek), ChatGPT Codex OAuth tokens,
and Telegram bot tokens are stored encrypted in `filo.db`. Decrypted API keys are passed directly
to provider constructors in memory—they are never exported to `os.environ`, never written to
plaintext background service definitions, and never included in `filo export`.

The pinned multilingual embedding model is downloaded from Hugging Face and performs document and
query inference locally. Vectors are stored packed as encrypted `float16` unit vectors and never
establish truth, evidence, origin, fit, or lifecycle.

Local AEAD encryption protects a copied database without `memory.key` and detects payload tampering
or row/table swapping. It does not protect against a compromised user account or operating system,
malware, screen capture, terminal history, or a backup containing both database and key.

## Memory modes

The current mode is shown by `filo privacy show`, Telegram `/status`, and Telegram `/privacy`.

- `standard` (default): encrypted transcript/history, claims, formulation, preferences,
  interventions, support choices, and semantic index.
- `transcript-only`: encrypted transcript/history only; no new structured or semantic mutations.
- `ephemeral`: in-process context only; no transcript, history, claims, formulation, intervention,
  support choice, wellbeing check, or semantic index item is persisted. Telegram still saves its
  update position in the local configuration store.

Changing mode does not retroactively delete data.

## External recipients

| Configuration | Data sent outside the device |
| --- | --- |
| Local Ollama or a same-device `local:` server + terminal | No conversation content is intentionally sent to a remote model or transport |
| `local:` server on another host of the operator's own network | The same model input, over that network to hardware the operator controls, reaching no third-party provider |
| Remote PydanticAI model | Current message, successful active-session history, separate bounded case-data JSON, and a verified skill body only when dynamically loaded |
| Experimental personal Codex OAuth | The same model input through the user's ChatGPT Codex account under that product's terms |
| Telegram | Incoming messages, replies, visible tool events/notices, and local records explicitly viewed in Telegram; model input also reaches the chosen provider |

To reduce latency and repeated input-token cost, Filo enables prompt caching where supported:

- On ChatGPT Codex (`codex:`), Filo passes the session ID as `conversation_id` so the backend gets
  session KV-cache routing affinity (`session-id`, `thread-id`, `prompt_cache_key`) across turns of
  the session.
- On remote providers that support prompt prefix caching (including Anthropic, OpenAI, and
  OpenRouter), Filo uses PydanticAI's `Caching()` capability and in-flight `CachePoint` markers on
  the stable instructions, tool schema, and session-history prefix (`CachePoint` markers are never
  persisted to SQLite).

Short-lived provider-side prefix caches live on the provider's infrastructure under that provider's
terms. They do not weaken zero-training warnings, do not make remote inference zero-retention, and
do not alter local-deletion boundaries: deleting or forgetting content locally cannot purge
provider-side caches or logs.

Ordinary OpenAI Responses requests set `store=false`, but provider abuse-monitoring or other
retention may still apply. Telegram bot chats are cloud chats and are not end-to-end encrypted.
Every external provider controls its own retention, training, abuse-monitoring, subprocessors,
transfer, and deletion rules.

No provider receives the local encryption key, local semantic vectors, stored credentials, WHO-5
wellbeing scores, internal protocol instructions as an exposed view, or provider thinking. A
dynamically loaded skill is part of model input for that turn. Provider thinking and repeated
instructions are removed before model history is persisted.

## Retention, export, and deletion

Retention defaults to indefinite (`None`) for raw messages, session summaries, and stale
hypotheses. `filo retention set`, `dry-run`, and `apply` configure or execute local retention;
policy is also applied at conversation startup and before retrieval when configured. There is no
background worker.

Every SQLite connection enables `PRAGMA secure_delete = ON` so deleted B-tree content is
overwritten with zeros inside SQLite pages. After destructive operations—`filo delete-data`,
`filo delete-session <id>`, `filo delete-before <date>`, wellbeing check deletion, secret removal
(such as `filo auth logout`), and `filo retention apply` when it changes any record—Filo also runs
a best-effort post-commit `VACUUM` with `PRAGMA temp_store = MEMORY` to rebuild `filo.db` without
freed pages and re-applies owner-only permissions. While `secure_delete` and `VACUUM` clear SQLite
freeblocks and freelist pages, they cannot guarantee physical erasure across SSD wear-leveling,
copy-on-write filesystems, OS swap files, or external backups and snapshots.

`filo delete-session <id>`, `filo delete-before <date>`, claim forgetting, corrections, retention,
and `filo delete-data` propagate to derived semantic entries, formulation links, summaries,
excerpts, intervention content, and pending IDs where applicable.

Asking in the conversation to forget something you said—via `forget_content`, available in every
memory mode—accepts an exact current-message request quote (polarity-checked so refusals are
rejected) alongside up to five exact earlier user quotes, specific retrieved `round_ids`, and/or
concrete `topic_terms`. Matched rounds are suppressed from retrieval, claims built on them are
archived, matching support choices and process preferences are deleted, summaries of closed
sessions carrying them are cleared, and reflections are withheld on still-open sessions holding
them. For forget requests (as opposed to concrete-detail corrections, where the correcting round
stays retrievable), Filo also stores encrypted `forgotten_topics` terms and `float16` anchor
embeddings locally so sibling or synonym rounds stay suppressed during retrieval; `filo delete-data`
clears that state along with the rest of the store. The underlying archived messages remain in
`filo.db` until local deletion.

`filo export` returns decrypted JSON (excluding stored credentials and secrets). Writing to a file
with `filo export --output <path>` uses an atomic write with owner-only permissions (POSIX `0o600`
or Windows NTFS owner-only DACL), but the resulting file is plaintext and must be protected.

Telegram replies, tool traces, and change summaries that Telegram has not yet accepted are kept
encrypted in a local queue table until delivery, and appear in `filo export` while pending. Every
deletion above, claim forgetting, and corrections discard all of them rather than sending content
that may quote deleted records; retention discards those queued before the cutoff that removed
data. In `ephemeral` mode they stay in process memory only and are lost if the listener stops.

Local deletion cannot delete data already held by a model provider or Telegram, or copies in
exports, backups, terminal capture, screenshots, or system-level logs. Delete Telegram messages or
the chat separately. Provider deletion must be handled under that provider's controls.

## Schema upgrades

Filo never reads, migrates, or modifies a data directory of Therapist, its earlier name; a directory
that still holds `thera.db` is refused. A newer Filo upgrades an older Filo store in place in one
transaction—including atomic migration from `filo-1` (Fernet) to `filo-2` (`AES-256-GCM` +
`HKDF-SHA256` + AAD), preserving the existing `memory.key` file—which is rolled back and leaves the
store unchanged if it fails its integrity or foreign-key checks or is interrupted. No plaintext
backup is created. A store written by a newer or unknown version is rejected without modification.

## Reporting

Do not put conversations, databases, exports, health information, credentials, or identifiers in a
GitHub issue. Use synthetic reproductions. Report vulnerabilities through
[GitHub private vulnerability reporting](https://github.com/matteodante/filo/security/advisories/new).
