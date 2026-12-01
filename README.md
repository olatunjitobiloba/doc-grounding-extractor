# Messy Document Extractor (`extractor.py`)

Built by Olatunji Oluwatobiloba Franklin ([@olatunjitobiloba](https://github.com/olatunjitobiloba)) as Project 1 for the GDG On Campus Covenant University AI Track.

This tool turns unstructured notices (Nigerian Pidgin chats, forwarded WhatsApp broadcasts, multi-date flyers, venue updates, and prompt-injection payloads) into schema-validated, source-grounded JSON using `google-genai` (`gemini-3.5-flash-lite`) and `Pydantic v2`.

## Pipeline Architecture

Constrained JSON decoding guarantees syntactic shape, not factual accuracy. Both `v1` and `v2` prompts run through the same pipeline in [`extractor.py`](extractor.py):

1. Escape `<document>` and `</document>` boundary variants (`sanitize_document`, including whitespace and tag attributes) before wrapping untrusted text.
2. Decode directly into `ExtractedRecord` (`Pydantic v2`) via Gemini `response_schema`.
3. Enforce deterministic Python checks (`grounding_checks`) across `event_date`, `secondary_dates`, placeholder strings (`tba`, `tbd`, `n/a`, `unknown`, `none`, `nil`, `null`, `to be announced`), virtual-venue cues, and whole-word venue grounding against the source text.
4. Feed sanitized schema or grounding error tags back into the retry loop so the model fixes failed fields instead of repeating the same broken call, while failing fast on non-transient `4xx` API errors.

## Measured Evaluation (`v1` Baseline vs `v2` Hardened)

Evaluated live on `gemini-3.5-flash-lite` across all 11 cases (66 scored fields, including 3 anonymized Nigerian WhatsApp broadcasts) in [`golden_set.json`](golden_set.json), with `POSTED_ON=2026-11-22`:

| Metric | `v1` Baseline | `v2` Hardened | Change |
|---|---:|---:|---:|
| Schema + Grounding Pass Rate | 100.0% | 100.0% | +0.0% |
| Field-Level Accuracy (66 fields) | 84.8% | 100.0% | +15.2% |
| Median Latency (`p50`) | 814 ms | 758 ms | -56 ms |
| Avg Tokens (`in / out`) | 169.1 / 91.6 | 522.1 / 86.2 | +353.0 / -5.4 |
| Est. Cost per 1,000 Docs* | $0.4705 | $0.7147 | +$0.2442 |

\*Calculated from [`eval_report.json`](eval_report.json) at reference Flash paid-tier rates (`$0.75 / 1M` input tokens, `$3.75 / 1M` output + thinking tokens).

## Failure Analysis & Tradeoffs

1. **What failed in `v1` (56/66 fields right):**
   - `c3_pidgin_relative`: left `event_date` null instead of resolving Pidgin `"tmrw"` against `POSTED_ON`.
   - `c4_two_dates`: picked the registration deadline (`2025-11-29` at `23:59`, `doc_type="deadline"`) instead of the main Saturday event (`2026-12-05` at `09:00`), and picked the wrong year (`2025`).
   - `peer_1_cross_year`: left `venue: null` on `"Apply online only"` instead of `"online"`.
   - `peer_2_venue_change`: labeled an updated venue schedule as `"announcement"` instead of `"event"`.
   - `wa_hackathon_virtual` (anonymized WhatsApp broadcast): expanded `"14th-21st December 2026"` into 7 daily dates (`Dec 15`..`21`) and returned `"Virtual"` instead of `"online"`.
2. **What changed in `v2` (66/66 fields right):**
   - Isolated prompt additions (`build_system_prompt("v2", ...)`): `doc_type` rules (`event` vs `deadline` vs `announcement`), event-vs-deadline priority, start/end representation for date ranges, cross-year rollover computed from `posted_on`, and explicit rules separating `"fully virtual"`/`"online only"` from bare RSVP/application URLs (`wa_discussion_fellowship`, `wa_bloomberg_meetup`).
   - Field accuracy moved from `84.8%` to `100.0%` (`+15.2%`) on `1x` attempt per case, trading `+353` system prompt input tokens per call (`+$0.2442` per 1,000 docs).
3. **Next production bottleneck:**
   - Free-tier runs require ~4.2s inter-call pacing (`evaluate.py`) to stay below the 15 RPM quota ceiling; high-volume batch ingestion requires bounded async workers with token-bucket rate limiting and PDF/OCR extraction upstream.

## Project Files

- [`extractor.py`](extractor.py): `ExtractedRecord`, `grounding_checks`, `sanitize_document`, self-healing retry loop, and CLI entrypoint
- [`evaluate.py`](evaluate.py): RPM-paced `v1` vs `v2` benchmark runner outputting `eval_report.json`
- [`test_extractor.py`](test_extractor.py): Offline `unittest` suite (`16` tests covering grounding guards, tag-variant sanitization, API error classification, retry repair hints, and scoring)
- [`golden_set.json`](golden_set.json): 11 benchmark cases (5 starter, 3 adversarial, and 3 anonymized WhatsApp group messages)
- [`eval_report.json`](eval_report.json): Full per-case latency, token counts, and diff measurements
- [`requirements.txt`](requirements.txt), [`.env.example`](.env.example), [`.gitignore`](.gitignore): Dependency and environment configuration

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
# Put GEMINI_API_KEY=... in .env

# Run offline unit tests
python -m unittest discover -v

# Run CLI extraction
python extractor.py "GDG workshop Thu 26 Nov @ Hall B, 4pm. Registration compulsory."

# Re-run live benchmark (paced for free-tier RPM)
python evaluate.py
```
