# Preparing a FY2025 snapshot

The Llama runtime reads a JSON object with `financial_fields`, `companies`, and optional `relations` and `pairs`. See [the synthetic fixture](../examples/snapshot.json) for a complete file. Keep the original field order for a trained checkpoint. The published checkpoints expect ten financial fields and an observed-value mask derived by the loader.

| Record | Required fields and conventions |
| --- | --- |
| Company | Unique `id`, an `evidence` list, and optional classification `outcome` with `year: 2025`, `label: 0` or `1`, and `complete: true` for verified negatives. |
| Finance | Unique `id`, `source_id`, `modality: "finance"`, an ISO 8601 `available_at` with an offset, and `values` keyed by the financial field names. Missing values are null or omitted. |
| News | The same identity and availability fields, `modality: "text"`, and `text`. |
| Image | The same identity and availability fields, `modality: "image"`, and `path` relative to the snapshot directory. Supply an availability timestamp for verified imagery. |
| Relation | `type` is `investment`, `supply`, or `competition`, with company IDs in `source` and `target`. Supply the timestamp and source ID. Investment records also carry `snapshot_date: "2024-12-31"`; the default competition policy expects `similarity` in [0.3, 1]. |
| Verified pair | `items` contains the two evidence IDs from the same firm, `available_at` records availability, and `weight` is in (0, 1]. Include `justification` and an `event_id` when available. |

The loader uses the 2023–2024 evidence window in UTC+8 and fits financial scaling on the training firms. The paper uses transductive graph propagation with training labels as supervision. Archive-level inclusion policies for undated images and relations are explicit in the snapshot and should be set only when reproducing a verified archive.

For the paper’s external pair manifest, supply JSON with `snapshot_sha256` computed over the exact snapshot file bytes and a `pairs` array. The Altman target file contains `year: 2025`, `name: "altman_zscore_2025"`, and a `values` object mapping company IDs to finite target scores.

The original benchmark requires authorized access to the dated financial and news records, downloaded visual evidence and its provenance, corporate relations, and Audit Analytics outcomes. The paper uses RavenPack news and independently collected Wikimedia Commons and Openverse imagery. Verify provider terms and any asset-specific permissions before redistributing data. The repository distributes a fictional example to show the schema and split behavior.
