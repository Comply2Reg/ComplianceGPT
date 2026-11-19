# Platform contract — regulation inventory spine

**Canonical copy:** `00-apps/c2r_cga_api/docs/platform-contract.md`  
Other repos keep a verbatim copy so clones stay self-contained.

## Coupling

Four independent GitHub repos share **runtime data only** — not code:

1. **MySQL table** `regulation_documents`
2. **S3 bucket** typically `regulens-uploaded-docs` (or `-dev`), env names vary by repo

| Repo | Role |
|------|------|
| `c2r-inventory-kit` | **Writes** rows + uploads PDFs |
| `c2r_cga_api` (ReguLens) | **Reads** / indexes into Milvus + Neo4j; may upsert app columns |
| `ComplianceGPT` | **Reads** for parse/extract → JSONL / chunks |
| `c2r_cga_ui` | Displays via API only |

## Uniqueness

`regulation_documents` unique key: `(regulator, url, document_type)`  
(CGA comments sometimes note `url` length limits on MySQL.)

Core fields used across writers/readers: `regulator`, `countries` / jurisdiction, `document_type`, `title`, `url`, `pdf_url`, `file_path` (local path or `s3://…`), `status` (`PENDING` / `DOWNLOADED` / `FAILED` / …).

## Body text (added 2026-09-20)

The crawler now captures each alert's body text, not just its metadata. Exactly
**one S3 object per document**:

| Source page | S3 object | `description` | `content_source` |
|---|---|---|---|
| has an attachment | the PDF/DOCX | page text, first 4,000 chars | `pdf` |
| has none | a **`.txt`** of the extracted text | the same text | `page` |
| GOV.UK Content API | `.txt` of the API body | the same text | `api` |

Two objects for one document would register as two rows and raise two alerts,
because ReguLens extracts a PDF's own text at index time.

`.txt` is deliberate — the CGA ingestion gateway parses `.pdf`, `.html`, `.htm`
and `.txt`, and rejects `.json`, `.xml` and extensionless keys with
`UNSUPPORTED_FILE_TYPE`.

New **crawler-owned** columns: `content_sha256`, `content_chars`,
`content_source`, and `text_path` — a path to the crawler's local full-text
cache, relative to its own data directory. `text_path` is **crawler-local and
nullable**; consumers must ignore it (the text they need is in S3 and, for the
first 4,000 characters, in `description`).

**This required one CGA change.** `list_s3_pdf_keys()` discarded every key that
was not `.pdf`, so a text object was never discovered, indexed or alerted on. It
is now `list_s3_ingestable_keys()` (`apps/regu_lens/s3_corpus.py`) and accepts
every format the ingestion gateway can parse. The old name remains as a
deprecated alias.

## S3 key convention (crawler)

Relative key under the bucket (country from config):

`{Country}/{REGULATOR}/{doc_type}/[{subtype}/]{sanitized_title}.{ext}`

Stored as `s3://<bucket>/{key}` in `file_path`. `{ext}` is `.pdf` when the page
carried an attachment and `.txt` when the page itself is the document.

The `{doc_type}` segment is now **always** present. It used to be dropped for
any regulator whose `config.yaml` lacked a matching `document_types` entry,
which mattered: the CGA poller derives `document_type` from the key and
`instrument_tier` from that, and the tier decides whether an alert is raised.

Env aliases seen in the wild:

- Crawler: `S3_BUCKET_NAME`, `AWS_*`
- CGA / SLM: `AWS_S3_BUCKET_REGU_LENS`, `S3_BUCKET`

Point local `.env` files at the **same** bucket + DB; do not symlink one `.env` across repos.

## Signals: real-time change monitoring (added 2026-11-07)

A second, lighter spine for **"something just changed"**: headlines, not documents. The crawler's
`regwatch` service (`watch_service.py`, long-running) polls regulator, government, legislation,
Parliament, EU-institution, events and news feeds every few minutes and writes two tables in the
same MySQL. It never fetches full text for these rows; full capture still goes through
`regulation_documents` + S3.

### `reg_watch_sources` (crawler-owned)

`id` (string, `REG:slug`, PK), `name`, `regulator`, `jurisdiction` (`GB`, `EU`, ISO-2 for a member
state, `GL` for global news), `source_kind`, `adapter` (`rss`, `atom`, `govuk_search`, `sitemap_delta`,
`gdelt`, `gnews`, `json_api`), `url`, `tier` (`P1` 3 min, `P2` 15 min, `P3` 60 min), `cadence_s`,
`enabled`, `licence`, `etag`, `last_modified`, `last_checked_at`, `last_ok_at`, `last_new_at`,
`last_status` (`ok`, `not_modified`, `error`, `disabled`), `last_error`, `consecutive_failures`,
`items_total`.

### `reg_signals` (crawler-owned, append-mostly)

| column | meaning |
|---|---|
| `id` | BIGINT auto-increment. **Consumers tail by `id > cursor`**; ids only grow. |
| `url_hash` | sha256 of `canonical_url`, **UNIQUE**. One row per canonical URL. |
| `url`, `canonical_url` | as published / normalised (lower-case host, no fragment, no `utm_*`) |
| `source_id` | FK-ish to `reg_watch_sources.id` (first source that saw it) |
| `regulator`, `jurisdiction`, `source_kind` | `source_kind` ∈ `regulator`, `government`, `legislation`, `parliament`, `eu_institution`, `news`, `events` |
| `signal_type` | `consultation`, `policy_statement`, `final_rule`, `guidance`, `dear_ceo`, `enforcement`, `speech`, `press_release`, `legislation`, `bill`, `sanctions`, `event`, `statistics`, `news`, `other` |
| `tier_hint` | advisory, same vocabulary as CGA `instrument_tier` (`binding_rule`, `supervisory_guidance`, `consultation`, …). CGA may disagree. |
| `title`, `snippet` | snippet ≤ 500 chars, from the feed description only |
| `published_at`, `first_seen_at`, `updated_at` | UTC. `published_at` falls back to `first_seen_at` when a feed has no date. |
| `event_date`, `closing_date`, `effective_date` | DATE, nullable, extracted by rules |
| `topics` | JSON list of taxonomy slugs |
| `cluster_id` | id of the first signal in a near-duplicate cluster (title simhash, 72 h window); equals `id` for a cluster head |
| `version`, `content_hash` | `version` starts at 1 and increments when the feed entry's title/snippet hash changes (`amended`) |
| `publisher` | outlet name for news rows, else the regulator |
| `lang`, `raw` | language code; small JSON of the original entry fields |

Ownership: the crawler writes both tables. **The API never writes them**; it keeps its own state
(`reg_watchlists`, `reg_signal_matches`, `reg_delivery_log`, `regwatch_state`) keyed by
`reg_signals.id`, and links a signal to a `regulation_documents` row by URL on its own side.

Crawler `is_alert` and CGA `ALERTABLE_TIERS` (below) stay as they are. Signals are the place where
enforcement, speeches and Dear CEO letters reach a user, so neither definition needs widening.

## FCA Handbook (added 2026-11-16)

The crawler job `FCA:handbook` (`c2r-inventory-kit` `regulators/fca/handbook_api.py`, hourly)
reads the FCA Handbook API (`https://api.handbook.fca.org.uk`, Bearer token
`FCA_HANDBOOK_API_KEY`) and diffs it provision by provision. Licence tier **AMBER**: retrieval and
internal use, not SLM training.

Tables, all **crawler-owned**; the API reads them and never writes them:

| table | one row per | notes |
|---|---|---|
| `fca_handbook_nodes` | block, sourcebook, chapter, section (`entity_id`, e.g. `sysc4`) | `last_modified` today; `future_modified` = latest change date within 180 days; `deleted` 0/1 |
| `fca_handbook_provisions` | (`chapter_id`, `provision_id`, `timeline`) | `timeline` `current` (in force today) or `future` (only provisions that differ at the horizon); `text` is plain text; `sha` = sha256(name, type, text); `instruments` JSON |
| `fca_handbook_changes` | provision change | `kind` added / modified / deleted, `timeline`, `effective_from`, old/new text (2,000 chars), `signal_id` |

Outputs per changed chapter:

- **One `regulation_documents` row**: `regulator=FCA`, `document_type=handbook`,
  `url=https://handbook.fca.org.uk/handbook/{chapter_id}`, `is_alert=0`,
  `content_category=BINDING_REGULATION`. Its object, at
  `United Kingdom/FCA/handbook/{SOURCEBOOK}/{chapter_id}.txt`, is **rewritten under the same key**
  when the chapter changes. The file starts `#! c2r-fca-handbook v1` and uses `#` chapter,
  `## section` and `### provision` lines. The API parses it one section per provision. It keeps
  the ETag it indexed in `metadata_json.indexed_etag` and re-indexes when the listing shows a new
  one. The poller never raises an alert for these documents.
- **One `reg_signals` row**: `source_id=FCA:handbook_api` (a `reg_watch_sources` row, adapter
  `fca_handbook`, P3), `signal_type=final_rule`. The URL depends on the change:
  - in force now: the chapter URL;
  - coming into force: `…/{chapter_id}?timeline=YYYY-MM-DD`, with `effective_date` set.

  A later change to the same chapter amends the row (`version` + 1). RegPulse alerts come from
  this signal, and it links to the document through the chapter URL.

The first run is a baseline: it fills the tables and S3 and emits no signals.

## Schema drift (do not “fix” casually)

**CGA-owned columns** (app side): e.g. `organization_id`, `indexing_status`, `instrument_tier`, lifecycle/governance fields.

**Crawler-owned extras** (UK / inventory): e.g. `content_category`, `priority`, `document_type_label`, `verticals`, `external_id`, `is_alert`, and — once the source registry v2 cutover lands — `alert_class` (A1–A14) and `tier` (GREEN/AMBER/RED licence tier).

Writers must not overwrite foreign columns blindly; readers should tolerate missing optional columns.

## “Alert” means two different things — this is deliberate, do not reconcile in code

| | an alert is | so an FCA Policy Statement is | and a speech is |
|---|---|---|---|
| crawler `is_alert`, from `ALERT_CATEGORIES` (`core/taxonomy.py`) | `SUPERVISION`, `ENFORCEMENT`, `INTELLIGENCE` | **not** an alert | an alert |
| CGA `ALERTABLE_TIERS` (`apps/regu_lens/instrument_tier.py`) | `binding_rule`, `supervisory_guidance`, `consultation` | an alert | **not** an alert |

The two sets have **no overlap**. A row the crawler flags `is_alert=True` never becomes a RegPulse alert, and a RegPulse alert is never flagged by the crawler.

Neither side should “fix” the other's definition unilaterally: widening the crawler's set rewrites `is_alert` on every existing row, and widening `ALERTABLE_TIERS` changes what RegPulse surfaces to every tenant. The agreed target set and the migration are in `c2r-inventory-kit/docs/alert-taxonomy.md`.

`instrument_tier` stays **CGA-owned and CGA-derived**. The crawler's registry carries an advisory `instrument_tier_hint`; where the two disagree, that is a finding to investigate, not an error to auto-correct.

## Local club path (this machine)

```
~/Documents/17-Comply2Reg/
  00-apps/c2r_cga_api
  00-apps/c2r_cga_ui
  09-inventory-kit/c2r-inventory-kit
  15-SLM/ComplianceGPT
```
