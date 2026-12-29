# EU AI Act Article 50 assessment record

**Licensing update — 2026-10-19:** Original Filo material remains AGPL-3.0-or-later,
which permits commercial use. [LICENSING.md](../LICENSING.md) now documents a separately negotiated
commercial route and third-party exceptions, including the bundled WHO-5 text. References below to
non-commercial operation describe the original alpha assessment, not an AGPL restriction. They do
not establish clearance for commercial licensing activity or delivery. Reassess the affected
assumptions before undertaking that activity; this update is not a new regulatory conclusion.

**Status:** post-deadline maintainer assessment recorded; reopen before hosted or commercial
distribution
**Date:** 2026-12-29 (initially assessed 2026-07-24)
**Scope:** free, non-commercial, adult-only public alpha published by Matteo Dante

This record applies the European Commission's final Article 50 guidance and the finalized 2026
Code of Practice on Transparency of AI-Generated Content to the actual alpha after the 2026
application deadlines passed. It is not legal advice or a compliance determination.

## Facts that are already clear

Filo is an AI system designed for a direct two-way exchange with natural persons. It produces
textual conversation through a terminal or Telegram and is distributed under the Filo name.
It uses third-party or local models but adds its own instructions, memory, tools, validation, storage,
and user interface.

The current product already tells a user clearly, before conversation, that:

- Filo is an AI;
- it is not therapy, diagnosis, medical advice, emergency care, or human monitoring;
- output can be wrong;
- the selected remote provider and Telegram receive required content.

This disclosure appears in the README, guided setup, terminal consent, Telegram consent, and the
Telegram bot description; Telegram `/status` restates the experimental AI identity and lack of
human monitoring. Throughout conversation, protocol instructions ask Filo to maintain an explicit
non-human AI identity and never claim human feelings. During long sessions, the runtime marks a
periodic in-session AI reminder due every 20 turns or after each 3-hour mark since the session
started and dynamically instructs the model to mention naturally that it is an AI rather than
emitting a banner or engagement check-in (an instruction to the model, not a hard deterministic
code gate).

The notices also disclose the current memory mode, local retention, local embeddings, dynamic
skill/model input, prompt caching, plaintext exports, and the limits of local deletion. These
details increase factual transparency; they are not a compliance determination.

## Role and obligation assessment

The Commission defines a provider as a person or body that develops or has an AI system developed
and places it on the EU market or puts it into service under its own name or trademark. For release
planning, Filo conservatively assumes that its publisher may be the provider of the composed
system rather than only a distributor of upstream models.

Article 2(12) does not create a general Article 50 safe harbor for free and open-source AI: its
exclusion expressly does not cover systems that fall under Article 50. Free distribution and an
open-source license therefore do not, by themselves, close this assessment.

Both official Article 50 deadlines have now passed:

- **2026-08-02:** Article 50 transparency obligations became generally applicable across the EU.
- **2026-12-02:** the limited Article 50(2) transition grace period for generative AI systems
  placed on the market before 2026-08-02 expired.

This alpha therefore no longer relies on pre-deadline transition status. Under the finalized 2026
European Commission Code of Practice on Transparency of AI-Generated Content, if Filo is treated as
a provider:

- **Article 50(1) human-interaction disclosure** is met without relying on the "obvious" exception
  through pre-interaction consent prompts in CLI and Telegram, transparent AI identity across
  setup and Telegram bot descriptions, Telegram `/status` (restating AI identity and no human
  monitoring), and periodic in-session AI reminder instructions (marked due by the runtime every
  20 turns or 3 hours).
- **Article 50(2) machine-readable marking and statistical text watermarking** under the finalized
  Code of Practice applies primarily to upstream generative model providers operating at generation
  time and includes short-text exemptions (free-form text under roughly 200 tokens, where
  statistical text watermarking is unreliable) alongside exclusions for source code and
  machine-to-machine outputs. Filo is a self-hosted client wrapper that does not train, host, or
  serve generative model weights; it passes replies from the user's chosen upstream or local model
  without stripping provider-embedded statistical watermarks, and does not invent custom downstream
  text markers.

Whether a self-hosted open-source client wrapper could still face residual downstream Article 50(2)
marking duties for longer replies when paired with unwatermarked remote or local models is not
treated as a settled exemption. This assessment records the current technical alignment without
claiming formal legal compliance.

## Release decision

As of 2026-12-29, the narrow, free, single-adult-user self-hosted source alpha continues on these
terms:

- keep explicit Article 50(1) disclosures and periodic 20-turn / 3-hour AI reminders intact across
  CLI and Telegram;
- preserve upstream model output rather than inventing an ad hoc, non-interoperable downstream text
  marker and calling it compliant;
- do not publish AI-generated text on matters of public interest under Article 50(4).

Reopen this assessment and obtain specialist legal review before any hosted or SaaS operation,
commercial licensing or paid distribution, organizational or clinical deployment, minor-facing
scope, maintainer-operated inference, or public-interest publishing feature. Reopen it as well if
the Commission adopts implementing acts, harmonized technical standards, or enforcement guidance
assigning downstream text-marking duties to self-hosted client wrappers. Record the source, date,
scope, rationale, and next review trigger on any change.

## Primary sources

- [Regulation (EU) 2024/1689, especially Articles 3 and 50](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)
- [European Commission final Article 50 guidelines, 20 July 2026](https://digital-strategy.ec.europa.eu/en/library/guidelines-transparency-obligations-providers-and-deployers-ai-systems)
- [European Commission Article 50 questions and answers](https://digital-strategy.ec.europa.eu/en/faqs/transparency-obligations-under-article-50-ai-act)
- [Code of Practice on Transparency of AI-generated Content](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content)
