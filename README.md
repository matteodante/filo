# Filo

**Experimental, self-hosted AI conversation for adult self-reflection.**

Filo runs in a terminal or one private, allowlisted Telegram chat. English is the default
language, with Italian available as an additional option. Filo keeps local state encrypted
and separates direct user reports from tentative agent hypotheses.

![Filo terminal demo: a user discusses postponing a project, and Filo helps explore what makes starting difficult.](docs/assets/filo-demo.gif)

*Illustrative conversation in the actual terminal UI. Messages are scripted and synthetic;
this is not a live model recording.* [Static image](docs/assets/filo-demo.png) ·
[Transcript](docs/assets/README.md)

Formerly published as Therapist (v0.1–v0.3).

[Filo: an AI that remembers you, and learns to forget](https://matteodante.it/en/blog/filo-memory)
covers why it exists, how its memory works for the person using it, and the study that made it simpler.

> [!WARNING]
> Filo is an AI, not a psychologist or psychotherapist. It is not therapy, diagnosis, medical
> advice, emergency care, or human monitoring. Its output can be wrong. The protocol is
> experimental and has not been clinically validated.

## License and commercial licensing

Original Filo code, protocol text, and documentation are open source under
[AGPL-3.0-or-later](LICENSE). Commercial use is allowed when its conditions are met. For uses
requiring an exception to the copyleft obligations, Matteo Dante can negotiate a
[separate commercial agreement](COMMERCIAL-LICENSING.md) for material he has rights to license.
This does not prohibit compliant commercial forks.

**Third-party exception:** the bundled WHO-5 questionnaire has separate non-commercial terms.
The current package is not cleared for unrestricted commercial reuse; an agreement with Matteo
cannot override those terms. Read [the licensing guide](LICENSING.md) and
[third-party notices](THIRD_PARTY_NOTICES.md). Contributors keep their copyright under the
[contribution process](CONTRIBUTING.md) and [CLA](CLA.md).

## Install

Both installers below select [Filo v0.5.0](https://github.com/matteodante/filo/releases/tag/v0.5.0),
the current experimental prerelease. Use the scripts from `main` to get this version.

**Upgrading from v0.4.0?** Stop Filo and its Telegram listener, then back up the entire
data directory, including `memory.key`, before installing. The first open upgrades the database
to `filo-2`. Older versions cannot open it. See the [v0.5.0 upgrade and rollback guide](docs/releases/v0.5.0.md).

macOS or Linux:

```bash
curl -LsSf https://raw.githubusercontent.com/matteodante/filo/main/install.sh | sh
```

Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/matteodante/filo/main/install.ps1 | iex"
```

The installer needs no administrator privileges, existing Python, or Git checkout. It pins the
immutable release source, installs an isolated Python 3.12 tool with the versions in `uv.lock`,
runs guided setup, and finishes with `filo doctor`. On Linux it selects the CPU build of PyTorch:
the embedding model runs on the CPU, and the default Linux build adds several gigabytes of CUDA
libraries.

Moving from Therapist: Filo never reads Therapist data. Run `thera telegram-service uninstall` and
`uv tool uninstall therapist-cli` first; the steps are in
[docs/releases/v0.4.0.md](docs/releases/v0.4.0.md).

## Architecture

Each turn uses one PydanticAI agent:

```text
message
  -> bounded encrypted longitudinal retrieval
  -> root protocol + compact verified skill catalog
  -> separate JSON case-data message
  -> one agent run with optional semantic skill/tool use
  -> validated reply
  -> atomic transcript and staged-state commit
```

The root protocol is never concatenated with user data. A skill body is loaded only if the model
semantically calls `load_skill`; no skill is also valid. At most one skill and one
intervention approach are used per turn. There is no keyword router, process classifier, state
machine, or stored chain-of-thought.

The experimental behavior pack in `protocols/transdiagnostic/` has a short root protocol and
thirteen skills (emotion, help and direction, formulation, repair including withdrawal ruptures,
review and follow-up, thinking, self-criticism, flexibility, a small behavioral step with an
obstacle and if-then fallback, practical problems, exploring ambivalence, clarifying a relationship,
and support/closure). The agent offers one owned observation when it has enough material, suggests
one small concrete step when change is wanted, follows up on what was tried, asks what ambiguous
wording means before giving emergency resources, responds to unverifiable premises without feeding
them, and in long sessions mentions from time to time that it is an AI.

Where supported, Filo uses prompt prefix caching (PydanticAI `Caching()` and in-flight `CachePoint`
markers, plus Codex session `conversation_id` affinity) to cut latency and repeated input-token
cost. `CachePoint` markers are never written to SQLite.

The agent may call tools repeatedly to refine retrieval or stage distinct evidence-supported
changes. Integrity is enforced over the whole staged turn—two new user reports, one new hypothesis,
one intervention change, exact evidence, valid IDs, and non-conflicting record mutations—before one
atomic commit.

The typed output contains the visible reply plus observable audit metadata: selected skill and
referenced claim/intervention IDs. Only the reply is shown as the conversational response. Replies
have a 4,000-character application cap; the protocol asks for the shortest natural form suitable to
the moment.

## Memory

Local state in `filo-2` is stored in encrypted SQLite using `AES-256-GCM` AEAD with `HKDF-SHA256`
domain-separated subkeys and per-row, table, and role AAD binding, owner-only permissions (POSIX
`0600`/`0700` and Windows protected NTFS owner-only DACLs), `PRAGMA secure_delete = ON`, and
best-effort post-deletion `VACUUM`. It includes transcripts, successful model history, sessions, claims, case
formulation, conversational preferences, intervention outcomes, coping plans, and unwanted effects,
support choices, encrypted forgotten-topic tombstones, and a derived semantic index.

- `origin` distinguishes `user_statement` from `agent_hypothesis`.
- `fit` independently records `fits`, `partly_fits`, `does_not_fit`, `unsure`, or an unreviewed
  state.
- `lifecycle` independently records `active`, `superseded`, or `archived`.
- Concrete details of your life are not extracted into claims: they stay in the encrypted
  conversation archive, where retrieval finds them. Claims are kept only for recurring patterns
  (including recurring strengths, resources, and exceptions) and stated preferences worth
  revisiting, plus hypotheses, interventions, and support choices.
- Exact evidence quotes support new user reports, reviews, corrections, preferences, and support
  choices. A pattern or preference may store that quote or shorten it by dropping your own words in
  their original order, never substituting or reordering them and never altering a negation, and
  the full quote stays beside it.
- No quote is taken out of the clause that qualified it, so a refusal cannot be recorded as
  agreement to an exercise.
- A hypothesis remains an agent hypothesis even when the user says it fits.
- Corrections preserve superseded history, with the time each claim stopped holding, in export
  while preventing old wording from returning in active context.
- What you say about another person, or about being watched or followed, is kept as your account,
  never as established fact about them.
- Conflicts remain explicit; semantic similarity never establishes truth.
- Claims record when you said something, and when it started only if you named a time; "last
  spring" stays a season, never a guessed date.
- Asking in the conversation to forget something you said, in any memory mode, matches up to five
  earlier quotes, retrieved `round_ids`, and/or `topic_terms` and stops the topic coming back
  through claims, support choices, conversational preferences, past conversations, and session
  summaries, even if it never became a claim; encrypted forgotten-topic terms and anchor embeddings
  keep sibling or synonym rounds suppressed during retrieval. The archive keeps it until you delete
  it locally.
- Correcting a detail you gave earlier ("actually I'm still in Rome") retires the old wording the
  same way, while your correction stays in memory.

Retrieval fuses in-process Okapi BM25 and local multilingual embeddings (stored packed as encrypted
`float16` vectors) via Reciprocal Rank Fusion (`RRF`), with a compound lexical gate (preventing
single common-word flooding while preserving exact proper-noun recall), Maximal Marginal Relevance
(`MMR`) diversity with a soft per-session cap, optional date/session/broad retrieval filters
(`since`, `until`, `session_id`, `broad`), focus, pinned unreviewed prior-session interventions,
process preferences ranked by relevance, conflicts, relevant sessions, the parts of the formulation
that bear on the message, hypotheses you rejected, and excerpts from every past exchange, not only
recent ones. The most recent session and today's date are always in context. Results are bounded as
complete JSON records. Missing embeddings fail closed.

## Privacy modes and retention

```bash
filo chat --memory-mode standard
filo chat --memory-mode transcript-only
filo chat --memory-mode ephemeral
filo privacy show
filo privacy set-default ephemeral
```

- `standard`: encrypted transcript/history plus all structured and semantic state.
- `transcript-only`: encrypted transcript/history, with no new claims, formulation mutations,
  intervention records, or support choices.
- `ephemeral`: process memory only; no conversation content is written to disk (Telegram still saves
  its update position).

Changing mode does not delete earlier data. Retention is disabled by default and can be configured
and applied explicitly:

```bash
filo retention show
filo retention set --raw-message-days 90 --session-summary-days none \
  --stale-hypothesis-days 180
filo retention dry-run
filo retention apply
filo delete-session <id>
filo delete-before 2026-01-01
```

Local deletion cannot remove provider, Telegram, plaintext export, backup, or terminal-capture
copies. See [PRIVACY.md](PRIVACY.md).

## Commands

```text
filo setup
filo chat [--plain] [--memory-mode standard|transcript-only|ephemeral]
filo telegram [--memory-mode standard|transcript-only|ephemeral]
filo telegram-service install|status|restart|uninstall
filo auth login|status|logout
filo memory show|case|sessions|interventions|wellbeing
filo memory recap [--weeks N]
filo memory review <id> fits|partly_fits|does_not_fit|unsure <evidence>
filo memory correct <id> <exact-replacement>
filo memory forget <id>
filo memory model status|verify|install|remove
filo privacy show|set-default
filo retention show|set|dry-run|apply
filo export [--output path]
filo delete-session <id>
filo delete-before <ISO-date>
filo delete-data
filo protocol validate
filo doctor
```

In chat: `/case`, `/memory [page]`, `/sessions [page|id]`, `/interventions [page]`,
`/correct <id> <text>`, `/forget <id>`, `/recap [weeks]`, `/wellbeing`, `/debug [on|off|status]`, `/retry`,
`/crisis`, `/end`, `/help`, and `/quit`. Tool traces are hidden by default. Enabling debug can reveal
sensitive details in the terminal and Telegram. The setting persists across both interfaces.
The full-screen Textual terminal UI provides an auto-growing multiline input
(`Enter` sends, `Shift+Enter` or `Ctrl+J` adds a newline, `Up`/`Down` browse history, `Tab`
completes slash commands), incremental Markdown streaming, collapsible tool traces, a
`CommandPalette`, `Esc` mid-turn cancellation, `Ctrl+Y` to copy the latest reply, a token/cache/cost
status bar, formatted memory views, and background rollover consolidation. The Telegram bot adds
`/start`, `/status`, and `/privacy`, merges rapid multi-message bursts into one turn, consolidates
expired sessions while idle, pauses typing once a draft streams, and handles Bot API 10.2
`stopped_message_generation` updates; its memory views are read-only, and correcting or
forgetting by ID, login, export, and deletion stay in the local CLI. Asking in the conversation to
correct or forget something works in both. Filo is instructed to clarify apparent exceptions
before retiring earlier information. If you ask to stop an exercise with no active record,
Filo can respond without creating an intervention record.

`filo setup` labels provider tiers explicitly. The sole release-cleared first-alpha support claim
is **Tier 1 (Evaluated Alpha)**: a personal ChatGPT Plus/Pro account through the experimental
`codex:` OAuth path (`codex:gpt-6.2-sol`), where a running chat or Telegram listener renews the
token automatically before expiry or after a 401 and picks up `filo auth logout` or a new login
without a restart. Setup also offers clearly labeled unevaluated **Tier 2 (API key)** providers
(Anthropic, OpenAI, Google Gemini, OpenRouter, DeepSeek — keys are stored encrypted locally and
passed directly to provider constructors without exporting them to `os.environ`) and **Tier 3
(Local)** providers (any reachable OpenAI-compatible `local:` server, configured via
`FILO_LOCAL_BASE_URL` defaulting to `http://localhost:8080/v1`, plus `ollama:`), with automatic
context-window probing across providers. Neither Tier 2 nor Tier 3 carries an alpha support claim.
Telegram checks private-chat type and numeric allowlist and keeps configuration secrets out of
process arguments and service definitions.

Between sessions, Filo remembers an experiment you agreed to try (what, when, what you expected, and
an optional WOOP `if-then` coping plan), asks how it went at the start of the next session, and keeps
unreviewed prior-session agreed experiments pinned in active context until reviewed. `/recap [weeks]`
lists recurring themes, sessions, `What shifted` (meaningful changes), what you tried (including
`if-then` plans), and what changed, from your records only. `/wellbeing` is an optional WHO-5
self-check: it is offered once, and reminders every two weeks come only if you turn them on. It
shows your scores, trend, and notable per-item shifts (`>= 2` points) locally without sending scores
to any model, and is never a diagnosis.

When a reply fails, Filo classifies the error per provider in English or Italian and says what to
do: a usage limit (with its reset time on Codex) or provider quota issue, a ChatGPT login or API key
problem, a conversation too long for the model (`/end`), a setup/model fix, or a temporary problem.
`/retry` sends the failed message again when retrying can help. `filo doctor` checks file
permissions, provider keys, the ChatGPT login, the Telegram service (including Linux systemd linger
and any legacy Therapist service on macOS, Linux, or Windows), and the last failure. A second
`filo telegram` for the same data directory refuses to start.

Type `/crisis` in chat or in the Telegram bot for emergency and crisis resources (Italy/EU and US)
in your locale. It is static text with no model call, so it works when the provider is down, and it
is not archived. The same text appears at the consent prompt, and in Telegram `/crisis` works
before consent.

## Storage upgrades

Filo started its own store as a clean break from Therapist, whose data directory it never reads.
From there on, a newer Filo upgrades an older Filo store in place when it opens it, in one
transaction — including atomic migration from `filo-1` (Fernet) to `filo-2` (`AES-256-GCM` +
`HKDF-SHA256` + AAD + packed `float16` vectors) while preserving `memory.key`. An upgrade that fails
its integrity or foreign-key checks or is interrupted is rolled back and leaves the store unchanged.
A Filo process started before the upgrade, such as the Telegram listener, stops and asks to be
restarted. A store written by a newer Filo is rejected without modification.

## Development

```bash
uv sync --all-groups --extra dev
uv run ruff format --check .
uv run ruff check .
uv run ty check src/filo
uv audit --locked
uv run coverage run -m pytest -m "not live"
uv run coverage report
uv run filo protocol validate
uv build
```

Live provider evals are opt-in and use synthetic transcripts only. The evaluation artifacts are
engineering regression aids, not clinical validation. Full project scope and constraints are in
[AGENTS.md](AGENTS.md); release gates are in [RELEASING.md](RELEASING.md).
