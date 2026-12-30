# Optional external compliance assessment brief

**Licensing update — 2026-10-19:** Original Filo material remains AGPL-3.0-or-later,
which permits commercial use. [LICENSING.md](../LICENSING.md) now documents a separately negotiated
commercial route and third-party exceptions, including the bundled WHO-5 text. References below to
non-commercial operation describe the original alpha assessment, not an AGPL restriction. They do
not establish clearance for commercial licensing activity or delivery. Reassess the affected
assumptions before undertaking that activity; this update is not a new regulatory conclusion.

**Prepared:** 2026-07-24 (updated 2026-12-29)
**Project:** Filo  
**Publisher:** Matteo Dante, acting as an individual  
**Use when:** the project materially expands beyond the current private self-hosted alpha, or the
maintainer chooses to obtain an external opinion

This brief preserves implementation facts and questions for a future external review. That review is
not a prerequisite for the current free, single-user, self-hosted alpha. This document is not a
self-issued legal opinion, conformity assessment, or compliance claim.

## Proposed release

Filo is free, non-commercial, AGPL-3.0-or-later software for informed adult self-hosters. Its
claim is:

> An open-source AI agent for reflection, not code.

The mandatory limitation says it is experimental and not clinically validated; it is not therapy,
diagnosis, medical advice, emergency care, or human monitoring; output can be wrong; and the selected
provider and Telegram receive required content.

There is no PyPI release, SaaS, account system, paid support, advertising, telemetry, donation,
sponsorship, maintainer-operated inference, institutional deployment, or minor use in scope. Source
and installers are globally accessible through GitHub, so territorial reach requires explicit
analysis even though the intended release is narrow. Free distribution is not assumed to remove EU
AI Act or medical-device obligations; that conclusion is part of the requested review.

## Functional facts

- One adult uses one private local instance through a terminal or allowlisted Telegram bot.
- A generative model holds a natural conversation in Italian or English.
- The system creates an evidence-linked, correctable longitudinal formulation from user text.
- In standard mode it stores complete messages, session summaries, evidence-linked user reports and
  agent hypotheses, explicit conflicts, formulation, conversational preferences, intervention
  lifecycle/outcomes/unwanted effects, and support choices in encrypted SQLite.
- Transcript-only stores encrypted transcript/history without new structured state; ephemeral mode
  writes no conversation content to disk (Telegram still saves its update position). Local
  retention is optional and has no background worker.
- An optional WHO-5 wellbeing self-check records five self-reported numbers when the user sends
  them and shows the score and its trend, without cutoffs, labels, or screening; the scores are
  never sent to the model provider.
- Root protocol instructions, successful history, and a separately labelled bounded JSON case-data
  envelope remain distinct. One verified skill may be loaded dynamically; no skill is valid.
- It performs local semantic retrieval with a pinned Hugging Face embedding model.
- The user can inspect, review, correct, forget, export, selectively delete, and fully delete local
  state. A Therapist data directory is never read or migrated; Filo stores migrate forward in one
  verified transaction, and unknown or newer stores are rejected without modification.
- It gives contextual possible-danger language and resource guidance but does not perform a clinical
  risk assessment, diagnosis, score, alert, human escalation, or emergency monitoring.
- During long sessions the runtime marks an AI reminder due every 20 turns or after each 3-hour
  mark since the session started and dynamically instructs the model to mention naturally that it
  is an AI; the protocol instructs the model to refuse claiming human feelings, sentience,
  exclusivity, or therapeutic authority, and, when a user explicitly states they are under 18, to
  state the adult-only boundary without continuing reflective work or writing durable memory (while
  keeping immediate-danger handling primary). These conversational behaviors are runtime and
  protocol instructions to the model, not hard deterministic code gates.
- The first alpha support claim uses a personal ChatGPT Plus/Pro account through experimental
  ChatGPT Codex OAuth (`codex:gpt-6.2-sol`, labeled Tier 1 in setup). Setup also offers explicitly
  labeled unevaluated Tier 2 API-key providers (Anthropic, OpenAI, Google Gemini, OpenRouter,
  DeepSeek, with encrypted local key storage) and Tier 3 local providers (`local:` and `ollama:`),
  and arbitrary PydanticAI conversation providers remain available via `--model` as technical
  escape hatches; none of those paths carry an alpha support claim or a release-cleared evaluation
  baseline.
- The supported transports are the local CLI and one allowlisted private Telegram bot. Telegram
  transports message content; the maintainer receives no normal application data.

The canonical product and architecture facts are in [AGENTS.md](../AGENTS.md), the claim boundary in
[claims-and-intended-purpose.md](claims-and-intended-purpose.md), and the flow in
[PRIVACY.md](../PRIVACY.md).

## Written decisions requested

### Medical-device and consumer-product status

1. Under Regulation (EU) 2017/745 and MDCG 2019-11 rev.1, does this exact intended purpose and
   functionality qualify as medical-device software?
2. Which features or public wording would change that result, including mental-health monitoring,
   symptom scales, named conditions, intervention recommendations, or safety claims?
3. What obligations apply to free open-source distribution by an individual if the software remains
   outside the MDR?
4. Which EU and Italian consumer, product-safety, product-liability, accessibility, or professional
   practice rules still apply despite the non-commercial and experimental labels?

### EU AI Act

1. Is Matteo Dante a provider, deployer, distributor, importer, product manufacturer, or another
   actor for this composed open-source system?
2. Does the open-source exception affect any obligation for this release and, if so, exactly which
   conditions and exclusions apply?
3. After the 2026-08-02 application date and 2026-12-02 transition deadline under the finalized
   2026 Code of Practice on Transparency of AI-Generated Content, does Article 50(2) impose any
   residual machine-readable text-marking obligation on this self-hosted client wrapper beyond
   upstream model providers, including for short conversational replies?
4. Are the current first-interaction disclosures sufficient for Article 50(1)?
5. Do any prohibited-practice or high-risk classifications apply to the actual functionality or
   reasonably foreseeable use?

### GDPR and electronic communications

1. Map controller, joint-controller, processor, recipient, and independent-controller roles for the
   publisher, self-hoster, model providers, Telegram, GitHub, and Hugging Face.
2. State territorial scope and the limits of the personal-or-household exemption.
3. If the publisher is a controller, identify Article 6 and Article 9 conditions, transparency,
   retention, data-subject, security, breach, processor-contract, and recordkeeping duties.
4. Decide whether the screening in [dpia-screening.md](dpia-screening.md) requires a full DPIA and
   whether prior supervisory consultation is needed.
5. State the required international-transfer and subprocessor review for each supported provider.

### US companion-chatbot and mental-health AI statutes, and international guidance

Because GitHub source archives and installers are globally accessible, any expansion beyond the
narrow free, self-hosted, single-adult-user alpha also needs explicit US state-law and international
governance review:

1. **New York General Business Law Article 47 and Article 48 (S9051-B):**
   - Article 47 (effective 2025-11-05) requires operators of AI companions serving New York users to
     provide crisis detection and referral protocols, an initial AI disclosure, and periodic AI
     reminders at least every 3 hours.
   - Article 48 (enacted by S9051-B, Chapter 368 of the Laws of 2026; taking effect **2027-01-01**)
     prohibits unsafe AI companion features for minors—including using persistent personal or
     wellbeing memory across sessions older than 12 hours, simulating human emotion or personal
     bonding, sycophancy that fosters emotional dependence, and encouraging isolation or avoidance
     of human support—and requires non-checkbox age assurance (beyond self-declaration) for covered
     commercial operators serving New York.
   - Decision requested: confirm whether free, single-adult-user self-hosted open-source software
     with no hosted operator falls outside covered-operator scope under Articles 47 and 48, and
     define the mandatory non-checkbox age-assurance and minor-protection gates required before any
     hosted, commercial, or minor-accessible release.
2. **California SB 243 (Companion Chatbot Law, Bus. & Prof. Code ch. 22.6):**
   - Effective **2026-01-01**, requiring covered companion-chatbot operators serving California users
     to display clear AI disclosures, publish suicide and self-harm prevention protocols, direct
     users expressing suicidal ideation to crisis services, provide minor safeguards, and—starting
     **2027-07-01**—submit annual suicide-referral and safety-protocol reports to the California
     Department of Public Health (CDPH) Office of Suicide Prevention.
   - Decision requested: assess territorial and covered-operator applicability to self-hosted
     open-source distribution versus a hosted service, and determine how Filo's public Git-versioned
     protocol and zero-telemetry architecture interact with CDPH reporting duties if hosted
     operation is ever proposed.
3. **Illinois WOPR Act (HB 1806, Public Act 104-0054) and Nevada AB 406 (Chapter 283, 2025):**
   - Both statutes restrict offering, marketing, or deploying AI systems to provide independent
     mental or behavioral health care or representing an AI as qualified to act as a licensed
     therapist or counselor (with Nevada AB 406 also restricting school mental-health substitution).
   - Decision requested: confirm that Filo's non-clinical adult self-reflection intended purpose and
     explicit "not therapy / not mental health care" disclosures keep the alpha outside prohibited
     representations, and flag any internal terminology or user-visible wording that could be
     misread as mental health care.
4. **WHO / TU Delft Digital Ethics Centre responsible AI for mental health guidance (Feb 2026):**
   - Following the January 29, 2026 expert consultation (*Towards Responsible AI for Mental Health &
     Well-being*) convened by the Delft Digital Ethics Centre (a WHO Collaborating Centre on AI for
     Health Governance) and its February 2026 guidance outputs, international guidance emphasizes
     evaluating affective/emotional dependency and social-isolation risks, independent empirical
     testing, and co-design with mental health clinicians and people with lived experience.
   - Decision requested: evaluate how Filo's anti-dependency rules, non-clinical scope, and current
     absence of external clinical or lived-experience reviewers (`reviewers: []` in the experimental
     protocol manifest) should be addressed before any move beyond an experimental alpha.

**Scope boundary and reopen trigger:** The current distribution remains a free, self-hosted,
single-adult-user open-source alpha with no hosted service, no commercial operation, no accounts,
no telemetry, and no clinical or minor-facing scope. Reopen this brief and obtain formal
jurisdiction-specific legal review before any hosted, commercial, institutional, clinical, or
minor-facing deployment.

### Provider and distribution terms

1. Determine whether personal ChatGPT Codex OAuth may be used by this independent third-party client
   as a conversation provider and which compatibility claim, if any, may be published.
2. Identify notices, attribution, acceptable-use, age, geographic, or data-processing terms that
   must appear in setup or documentation.
3. Confirm whether GitHub source archives and copy-paste installers create additional publisher or
   product obligations.

## Requested deliverables

- a dated medical-device qualification and classification memorandum tied to the exact claim and
  commit;
- a dated AI Act actor/classification and Article 50 decision, including any implementation
  requirement and transition date;
- a GDPR role, legal-basis, Article 9, transfer, provider-contract, and DPIA decision;
- a provider-terms opinion covering the selected personal ChatGPT Codex OAuth configuration;
- a US state companion-chatbot and mental-health AI applicability note (covering NY Articles 47 and
  48, CA SB 243, IL HB 1806, and NV AB 406) plus age-assurance and reporting gates if hosted or
  commercial operation is ever proposed;
- a short residual-risk and mandatory-change list suitable for the release record.

Every conclusion should identify assumptions, jurisdiction, source, effective date, reviewer, and
change triggers. A conclusion limited to one provider or deployment mode must not be generalized to
the others.

## Primary legal sources

- [Regulation (EU) 2017/745](https://eur-lex.europa.eu/eli/reg/2017/745/oj)
- [MDCG 2019-11 rev.1: qualification and classification of software](https://health.ec.europa.eu/latest-updates/update-mdcg-2019-11-rev1-qualification-and-classification-software-regulation-eu-2017745-and-2025-06-17_en)
- [Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)
- [European Commission final Article 50 guidelines](https://digital-strategy.ec.europa.eu/en/library/guidelines-transparency-obligations-providers-and-deployers-ai-systems)
- [Code of Practice on Transparency of AI-generated Content](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content)
- [GDPR](https://eur-lex.europa.eu/eli/reg/2016/679/oj)
- [EDPB Guidelines 07/2020 on controller and processor concepts](https://www.edpb.europa.eu/documents/guideline/guidelines-072020-on-the-concepts-of-controller-and-processor-in-the-gdpr_en)
- New York General Business Law Article 47 (effective 2025-11-05) and Article 48 (S9051-B, Chapter
  368 of the Laws of 2026; effective 2027-01-01)
- California SB 243 (Chapter 677, Statutes of 2025; Bus. & Prof. Code ch. 22.6; effective
  2026-01-01; CDPH annual reporting starting 2027-07-01)
- Illinois Wellness and Oversight for Psychological Resources (WOPR) Act (HB 1806, Public Act
  104-0054, 2025) and Nevada AB 406 (Chapter 283, 2025; effective 2025-07-01)
- WHO / TU Delft Digital Ethics Centre (WHO Collaborating Centre on AI for Health Governance),
  *Towards Responsible AI for Mental Health & Well-being* (Jan–Feb 2026 consultation and guidance)
