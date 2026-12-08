# Data Pipeline — Manabí Extreme Rainfall Prediction

**Task:** Task 02 — Dataset Design Review and Corrections  
**Version:** 1.1  
**Date:** 2026-11-30  
**Status:** Corrected plan; execution blocked pending owner approval and a verified land mask.  
**Companion document:** `docs/dataset_design.md`

---

## 1. Purpose

This document specifies the reproducible pipeline that builds the IMERG-based Manabí extreme-rainfall dataset:

1. Resolve and pin the IMERG version.
2. Authenticate with NASA Earthdata.
3. Build a complete daily date/granule index.
4. Download only the corrected Manabí crop via OPeNDAP DAP4.
5. Validate and store the gridded time series.
6. Build and verify separate target and land masks.
7. Compute training-only `q95_all` thresholds.
8. Generate labels with explicit invalid values.
9. Build chronological and spatial splits.
10. Export PyTorch-compatible datasets.

The pipeline **does not** download the full global archive, train models, or implement an API. It predicts extreme rainfall, not floods or impacts.

---

## 2. Preconditions and safety rules

Before execution:

- The project owner has approved the corrected design and pipeline start.
- `reports/satellite_data_feasibility.md` and `reports/task_02_design_review.md` have been reviewed.
- The official boundary exists at `data/raw/manabi_boundary.geojson`.
- A **verified land mask** source has been approved and stored; the provincial polygon alone is not a land mask.
- An Earthdata account exists and the GES DISC EULA has been accepted.
- `%USERPROFILE%\_netrc` exists locally with Earthdata credentials, or environment variables are set for the session. Credentials must never be written to the repository.
- The Python environment has `numpy`, `netcdf4`, `earthaccess`, `requests`, `xarray`, `rasterio` and `scipy`. No new dependency is required for the data pipeline.

Hard rules:

- Do not mix IMERG versions or processing runs.
- Do not download global granules for the full record.
- Do not interpolate missing dates or labels.
- Do not treat fill values as zero.
- Do not compute thresholds or scalers on validation/test data.
- Do not use random day or cell splits.
- Do not use `polygon_target_mask` as a land mask, and do not treat it as the final eligible target set.
- Do not overwrite existing audit files or samples.
- Do not start the full download until the corrected single-date test and the 100-date smoke test pass.

---

## 3. Version gate

### 3.1 CMR check

Query CMR at the start of every pipeline run:

```text
https://cmr.earthdata.nasa.gov/search/collections.json?short_name=GPM_3IMERGDF
```

Record:

- collection concept ID;
- version;
- temporal extent;
- granule count;
- latest granule date;
- query timestamp.

Expected V07 state at the time of this design:

| Field | Expected |
|---|---|
| Short name | `GPM_3IMERGDF` |
| Version | `07` |
| Concept ID | `C2723754864-GES_DISC` |
| Coverage | 1998-01-01 → 2025-09-30 |
| Granules | 10,135 |
| Latest granule | 2025-09-30 |

### 3.2 Gate logic

```text
if a V08 Final collection exists:
    STOP.
    Re-baseline to V08: new collection ID, full record, new thresholds/labels/checksums.
    Do not concatenate V07 and V08.
elif only V07 exists:
    proceed with V07 Final.
else:
    STOP and investigate.
```

If V08 becomes available mid-download:

- Do not switch mid-stream.
- Either finish and freeze the V07 dataset, or discard partial V07 output and restart cleanly with V08.
- Record the decision in the dataset card.

### 3.3 Version record

Write to `data/processed/imerg_v07_manabi_dataset_card.json`:

- product, version, concept ID, DOI;
- CMR query timestamp;
- granule count and latest granule;
- version-gate result (`v07_only`, `v08_available`, etc.).

---

## 4. Date and granule index

### 4.1 Expected dates

Generate the complete UTC calendar-day sequence:

```text
1998-01-01 → 2025-09-30
```

Expected count: **10,135**.

Checks:

- unique dates;
- strictly increasing;
- no duplicates;
- no missing dates in the expected sequence.

### 4.2 Granule mapping

For each CMR granule:

- parse the date from the granule UR (e.g., `...20250930-S000000...`);
- assert one granule per date;
- if duplicates exist, abort and investigate;
- if a date is missing, record it; do not synthesize data.

### 4.3 Usable sample days

The first sample day is `1998-01-07` (input 1998-01-01..07; label 1998-01-08).  
The last sample day is `2025-09-29` (input 2025-09-24..30; label 2025-09-30).

After the 7-day warm-up and the two 7-day purge gaps, there are **10,114 sample days**.

---

## 5. Authentication

### 5.1 Recommended method

Use a local `_netrc` file outside the repository:

```text
machine urs.earthdata.nasa.gov login <EARTHDATA_USER> password <EARTHDATA_PASSWORD>
```

Then:

```python
import earthaccess

auth = earthaccess.login(strategy="netrc")
if not auth.authenticated:
    raise RuntimeError("Earthdata authentication failed")
session = auth.get_session()
```

### 5.2 GES DISC EULA

The first download may fail with `EulaNotAccepted`. Accept the **NASA GES DISC DATA ARCHIVE** EULA at:

```text
https://urs.earthdata.nasa.gov/profile
```

EULAs → Accept New EULAs.

### 5.3 Credential safety

- Never hardcode credentials in scripts, notebooks, JSON, logs or documentation.
- Never print session tokens or the contents of `_netrc`.
- Do not commit `_netrc`.
- If environment variables are used, set them only for the session and do not persist them in the repository.

---

## 6. OPeNDAP DAP4 subsetting

### 6.1 Why DAP4

The V07 daily files contain `Int8` variables. DAP2 requests fail with a representational error; use the DAP4 NetCDF-4 response.

- DAP2 endpoint: `.dds` → HTTP 400.
- DAP4 endpoint: `.dap.nc4` → HTTP 200.

### 6.2 Corrected crop indices

The file stores `lat` ascending (`-89.95 → 89.95`) and `lon` ascending (`-179.95 → 179.95`). DAP4 indices refer to these **original ascending** axes. The storage array is flipped to descending latitude only after reading.

The earlier request `lat 880..904` used original ascending indices and was correct for the old 25 × 17 crop (`-1.95 → 0.45`). The design error was treating descending storage indices `893..921` as DAP4 indices.

The corrected 3-cell-context crop is:

- longitude indices: `988..1008` (21 columns)
- original DAP4 latitude indices: `878..906` (29 rows), `-2.15 → 0.65`
- descending storage latitude indices: `893..921` (29 rows), `0.65 → -2.15`
- file dimension order: `(time, lon, lat)`
- returned shape per variable: `(1, 21, 29)`
- after transpose to `(lat, lon)` and latitude flip: `(29, 21)`

The existing `data/processed/imerg_manabi_sample.npz` is 25 × 17 (original DAP4 `lat 880..904`, descending storage `lat 895..919`, `lon 990..1006`). It is audit evidence only and must not be overwritten; it has only a one-cell buffer.

The indices `878..906` and `988..1008` are documented hypotheses derived from the local V07B granule. They must be confirmed by the single-date DAP4 test; do not treat them as observed DAP4 results before that test passes.

### 6.3 Constraint expression

```text
precipitation[0:1:0][988:1:1008][878:1:906];
precipitation_cnt[0:1:0][988:1:1008][878:1:906]
```

The data CE above does **not** explicitly request coordinates. Request them explicitly, as a separate hypothesis to validate:

```text
lat[878:1:906];lon[988:1:1008];time[0:1:0]
```

If DAP4 rejects or omits the coordinate request, fetch the full `lat`, `lon` and `time` variables and slice them locally. Do not assume coordinate variables are present just because data variables were returned.

Optional QC variable:

```text
precipitation_cnt_cond[0:1:0][988:1:1008][878:1:906]
```

### 6.4 Request pattern

```python
base = (
    "https://opendap.earthdata.nasa.gov/collections/"
    "C2723754864-GES_DISC/granules/"
    "<percent-encoded-granule-ur>"
)
ce_data = (
    "precipitation[0:1:0][988:1:1008][878:1:906];"
    "precipitation_cnt[0:1:0][988:1:1008][878:1:906]"
)
ce_coords = "lat[878:1:906];lon[988:1:1008];time[0:1:0]"

# Preferred: request data and coordinates together. If the endpoint rejects
# the coordinate CE, fall back to ce_data alone and fetch full coordinates.
ce = ce_data + ";" + ce_coords
response = session.get(
    base + ".dap.nc4",
    params={"dap4.ce": ce},
    timeout=90,
)
response.raise_for_status()
```

Parse in memory:

```python
import netCDF4
import numpy as np

ds = netCDF4.Dataset("inmemory.nc", memory=response.content)
ds.set_auto_maskandscale(True)

var = ds["precipitation"]
fill = np.float32(var.getncattr("_FillValue"))
precip = np.ma.filled(var[0], fill).T[::-1, :]      # (29, 21), lat descending

cnt_raw = ds["precipitation_cnt"][0]
assert cnt_raw.dtype == np.int8
assert not np.ma.is_masked(cnt_raw)
count = np.ma.getdata(cnt_raw).T[::-1, :]            # (29, 21), lat descending

if not {"lat", "lon", "time"} <= set(ds.variables):
    raise RuntimeError("coordinate variables missing; fetch full coordinates")
lat_dap4 = np.ma.getdata(ds["lat"][:])
lon = np.ma.getdata(ds["lon"][:])
time = np.ma.getdata(ds["time"][:])
assert lat_dap4.shape == (29,) and lon.shape == (21,) and time.shape == (1,)
lat = lat_dap4[::-1]                                 # (29,), storage descending
```

No temporary global file is needed. If coordinates are absent from the data response, issue the coordinate CE separately or fetch full `lat`/`lon`/`time` and slice locally; never infer coordinates from the data array shape.

### 6.5 Granule URL source

Prefer the CMR `RelatedUrls` entry whose type/subtype identifies OPeNDAP. Fallback construction:

```text
https://opendap.earthdata.nasa.gov/collections/C2723754864-GES_DISC/granules/<url-encoded-granule-ur>
```

Do not hardcode a year/month path.

### 6.6 Location-correct smoke test

Before any full download:

1. Request **one date** with the corrected data CE (`lat 878..906`, original ascending) and the coordinate CE, or a documented fallback.
2. Assert HTTP 200.
3. Assert each data variable has shape `(1,21,29)`.
4. Assert `lat`, `lon` and `time` are present with shapes `(29,)`, `(21,)` and `(1,)`; if absent, use the documented fallback and record which path was used.
5. Assert the returned latitude axis is ascending `-2.15 → 0.65`; assert longitudes are `-81.15 → -79.15`; assert `time` matches the granule date.
6. Assert `precipitation` is masked or has `_FillValue` sentinel values and that the fill sentinel is preserved, not silently dropped.
7. Assert `precipitation_cnt` is `int8`, unmasked, and within `0..48`.
8. Assert the transformed array is `(29,21)` with latitude descending `0.65 → -2.15` and longitude ascending.
9. Assert the transformed crop contains target latitudes `0.35` and `-1.85` and longitudes `-80.85` and `-79.45`.
10. Record the response size and checksum.

This test was **not** executed during Task 02; it is a prerequisite for the 100-date test.

---

## 7. Download and checkpointing

### 7.1 Unit of work

Download one UTC day at a time; checkpoint per calendar year.

Output directory:

```text
data/interim/imerg_v07_manabi/
```

Example files:

```text
1998.npz
1999.npz
...
2025.npz
```

Each file contains:

| Array | Shape | Dtype |
|---|---|---|
| `precip` | `(days_in_year, 29, 21)` | float32 |
| `count` | `(days_in_year, 29, 21)` | int8 |
| `dates` | `(days_in_year,)` | `<U10` |
| `lat` | `(29,)` | float64 |
| `lon` | `(21,)` | float64 |
| `polygon_target_mask` | `(29, 21)` | bool |
| `land_mask` | `(29, 21)` | bool |
| `context_mask` | `(days_in_year, 29, 21)` | bool |
| `polygon_target_count` | scalar | int16 |
| `target_land_conflicts` | `(n,)` | int16 |
| `land_mask_source` | scalar | `<U64` |

`eligible_target_mask` and `eligible_target_count` are added after thresholds are computed; they are not present in per-year download files. Raw download checkpoints may omit the static masks; the finalized per-year file is written after the mask and QC stages and atomically replaces the raw checkpoint.

Preserve the raw `_FillValue` (-9999.9) in `precip`; masking happens in the QC stage.

### 7.2 Resumability

- If a per-year file exists and passes shape/date/checksum validation, skip it.
- If a file is incomplete, redownload that year.
- Write to a temporary file and atomically rename on success.
- Record per-year SHA-256 checksums in the dataset card.

### 7.3 Concurrency and retries

- Start with 4 workers; increase to 8 only after the 100-date smoke test.
- Retry transient failures (HTTP 429, 500, 502, 503, 504, timeouts) with exponential backoff.
- Suggested schedule: 2, 4, 8, 16, 32, 60 seconds; maximum 5 attempts.
- On 401/403: stop and fix authentication/EULA; do not retry blindly.
- On 302 to a login page: the session expired; re-authenticate.
- On 400 DAP2 error: switch to the DAP4 `.dap.nc4` endpoint.

### 7.4 Throughput test

Before the full run:

1. Select 100 dates spanning 1998, 2005, 2015, 2020 and 2025.
2. Download with the production request path.
3. Verify:
   - HTTP 200 for every request;
   - shape `(1,21,29)` for each data variable;
   - units `mm/day`;
   - `lat`, `lon` and `time` are present with the documented shapes and coordinate values, or the documented fallback path is used;
   - `precipitation` fill sentinels are preserved and `precipitation_cnt` is unmasked `int8` in `0..48`;
   - no global granules downloaded;
   - average bytes/request and wall time.
4. If the error rate exceeds 1% or the projected full run is impractical, reduce workers or revise the strategy before proceeding.

---

## 8. Mask stage

### 8.1 `polygon_target_mask`

- Rasterise the official polygon on the 29 × 21 grid.
- Use centre-in-polygon as primary.
- Assert `polygon_target_mask.sum() == 158`; store `polygon_target_count = 158`.
- Store local indices and both global index spaces: descending storage and original DAP4 ascending.
- Compare with the existing 25 × 17 audit sample after accounting for the different crop; any difference must be explained.

`polygon_target_mask` defines the target universe. It is not a land mask and not the final training mask.

### 8.2 `land_mask`

- Load the approved land-mask source.
- Rasterise/sample it to the IMERG 29 × 21 grid with a documented rule.
- Record source, version, resolution, licence, rasterisation rule and SHA-256.
- Inspect the coast and islands visually.
- Do not use CHIRPS as the primary land mask; the CHIRPS `-9999` proxy is sensitivity only.
- For every polygon target, check `land_mask`. If a target is not land, record its cell ID in `target_land_conflicts`, report it, and investigate. Do not silently drop it or change the 158-cell record.

### 8.3 `eligible_target_mask`

After thresholds and observation counts are computed:

```text
eligible_target_mask = polygon_target_mask
                       & land_mask
                       & (valid_days >= 1000)
                       & (wet_days >= 100)
                       & (q95_all >= 1.0)
```

- Store `eligible` `(158,)`, `exclusion_reason` `(158,)` and `eligible_target_count`.
- `eligible_target_count <= 158`; report it. Never overwrite `polygon_target_count`.
- Targets that fail land or eligibility remain in the 158-cell record with `labels=-1` and an exclusion reason.

### 8.4 `context_mask`

For every day and crop cell:

```text
context_mask = land_mask
               & inside_crop
               & isfinite(precip)
               & (precip != -9999.9)
               & (precip >= 0)
               & (count > 0)
```

`polygon_target_mask`, `eligible_target_mask` and `context_mask` must be stored separately. Do not collapse them into one ambiguous `mask` array.

### 8.5 Five spatial states

| State | `polygon_target_mask` | `land_mask` | Observation | Use |
|---|---:|---:|---|---|
| Outside province, land | 0 | 1 | valid | Valid context; not a target |
| Ocean | 0 | 0 | any | Mask 0; never dry land |
| Land outside province | 0 | 1 | valid | Valid context; not a target |
| Outside available crop | 0 | unknown | any | Mask 0; abort if it affects a target patch |
| Missing temporal observation | target may be 1 | 1 | missing | Context mask 0; target sample invalid if target cell |

---

## 9. Quality-control stage

### 9.1 Automated checks

| Check | Rule | Action |
|---|---|---|
| Missing dates | Expected 10,135 unique dates | Log; exclude affected windows |
| Duplicate dates | One granule per date | Abort and investigate |
| Fill values | `-9999.9` is missing | Mask; never use as 0 |
| NaN/Inf | Invalid | Mask |
| Negative precipitation | `< 0` invalid | Mask and log |
| Implausible outliers | `> 1000 mm/day` | Flag; review; do not silently clip |
| Count range | `0 <= precipitation_cnt <= 48` | Abort on out-of-range |
| Grid shape | `(29,21)` every day | Abort on mismatch |
| Coordinates | Storage `lat` descending `0.65 → -2.15`; `lon` ascending `-81.15 → -79.15`; DAP4 response `lat` ascending before transform | Abort on mismatch |
| Units | `mm/day` | Abort on mismatch |
| Polygon target mask | `polygon_target_count == 158` | Abort on mismatch |
| Eligible target mask | Subset of polygon & land; `eligible_target_count <= 158` | Abort on violation; report count |
| Target land conflicts | None, or recorded/explained | Report and investigate; preserve 158 |
| Duplicate cells | Unique `(lat_idx, lon_idx)` | Abort on duplicates |

### 9.2 `precipitation_cnt` criteria

`precipitation_cnt` is the number of valid half-hourly retrievals (0–48). It is a coverage/sampling indicator, not a guarantee of precipitation accuracy.

The pipeline must audit three criteria on the full dataset before choosing a primary rule:

| Criterion | Expected effect | Status |
|---|---|---|
| `count > 0` | Maximum coverage; accepts days with at least one retrieval; may include noisy low-sample days | Recommended primary |
| `count >= 12` | At least ~6 hours of retrievals; fewer valid days, potentially more stable q95 | Sensitivity; quantify |
| `count >= 24` | At least ~12 hours; strictest, may bias against coastal/mobile-retrieval cells | Sensitivity; quantify |

For each criterion, report:

- number and fraction of valid observations;
- temporal coverage by year and month;
- number of eligible cells after the 1,000-day/100-wet-day rules;
- `q95_all` stability (bootstrap CI and decade difference);
- positive-label prevalence per split.

These calculations require the full dataset and are **not** performed in Task 02. Do not claim expected counts.

Recommended primary: `count > 0`, because the Final product already applies retrieval quality control, and a higher arbitrary cutoff would discard valid observations without evidence. The `>=12` and `>=24` variants are mandatory sensitivity analyses; if they materially change eligibility or label prevalence, the owner must approve a change.

### 9.3 Validity definitions

For a target cell and day:

```text
target_observation_valid = land_mask
                           & isfinite(precip)
                           & (precip != -9999.9)
                           & (precip >= 0)
                           & (count > 0)
```

For a sample at target cell `c`, label day `t+1`, and input days `t-6..t`:

```text
valid(t, c) = eligible_target_mask[c]
              & target_observation_valid(t+1, c)
              & all(target_observation_valid(t-6..t, c))
```

For a context cell and day:

```text
context_valid = land_mask
                & isfinite(precip)
                & (precip != -9999.9)
                & (precip >= 0)
                & (count > 0)
```

Primary labels use `valid`; `count >= 12` and `count >= 24` are sensitivity variants. Missing target data is never a dry day. Missing **neighbouring context** data does not invalidate the sample; it is masked by `context_mask`.

### 9.4 Combined arrays

After all years pass QC, concatenate into:

```text
data/processed/imerg_v07_manabi_timeseries.npz
```

Required arrays and dtypes are defined in `docs/dataset_design.md` §8.2.

Assertions:

- `precip.shape == (10135, 29, 21)`;
- `count.shape == (10135, 29, 21)`;
- `dates` length 10,135 and strictly increasing;
- `polygon_target_mask.sum() == 158` and `polygon_target_count == 158`;
- `eligible_target_mask` is a subset of `polygon_target_mask & land_mask`;
- `eligible_target_count <= 158` and is reported;
- `target_land_conflicts` is empty or fully recorded and explained;
- `context_mask.shape == (10135,29,21)`;
- no valid negative, fill or infinite precipitation;
- no valid count outside 0–48.

---

## 10. Threshold computation

### 10.1 Training-only rule

Use only **training label dates**:

```text
1998-01-08 → 2017-12-31
```

Never include validation or test dates. Input-window warm-up dates are not label dates and must not contribute to thresholds.

### 10.2 Per-cell statistics

For each target cell:

- `valid_days`: count of valid training label days.
- `wet_days`: count of valid training label days with `precip >= 1.0 mm/day`.
- `q95_all`, `q90`, `q99`: percentiles of all valid training precipitation.
- `q95_wet`: 95th percentile of valid wet days.

### 10.3 Eligibility

A cell is eligible for a primary per-cell threshold if:

- `valid_days >= 1000`;
- `wet_days >= 100`;
- `q95_all >= 1.0 mm/day`.

If `q95_all < 1.0`, **exclude the cell from the primary target set** and record the reason. Do not substitute `q95_wet` automatically. If `valid_days` or `wet_days` fail, exclude the cell; a documented regional fallback may be reported as sensitivity, not as the primary dataset.

### 10.4 Stability diagnostics

- Moving block bootstrap with block length **7 days**, 1,000 resamples.
- Build blocks on the contiguous **daily training calendar**, not on a compressed vector of valid observations.
- Keep missing dates in place; do not concatenate valid observations across gaps. This preserves the precipitation/validity correspondence.
- Use circular block starts over the full training calendar, wrapping from the last day to the first; do not truncate blocks at the series ends. If a resampled block has no valid observation, redraw it and record the count.
- Each resample concatenates calendar blocks with missing slots retained, then computes `q95_all` from the valid values in that resample.
- Report the 2.5/97.5 percentiles of `q95_all`.
- Sensitivity: block lengths 14 and 30 days, using the same calendar and edge rule.
- Compare `q95_all` on 1998–2007 vs 2008–2017.
- Flag if CI half-width > 20% of `q95_all`, or relative decade difference > 25%.
- Flagged cells remain in the dataset but are reported; run a pooled/regional-threshold sensitivity.

An i.i.d. day bootstrap is not the primary method because daily precipitation is autocorrelated. The block bootstrap preserves short-range dependence; block length remains a sensitivity parameter. Calendar-day blocking also prevents an artificial compression of the time axis when observations are missing.

### 10.5 Freeze and checksum

Save:

```text
data/processed/imerg_v07_manabi_thresholds.npz
```

Also save a JSON sidecar with:

- training label date range;
- eligibility criteria;
- number of eligible/excluded cells and reasons;
- bootstrap method, block length, daily-calendar rule, circular-edge rule and redraw count;
- SHA-256 of the threshold arrays;
- timestamp.

Freeze before validation/test. Do not recompute after seeing test metrics.

---

## 11. Label generation

### 11.1 Sample index

For each sample day \(t\) and target cell \(c\):

- input dates: \(t-6..t\);
- label date: \(t+1\);
- label: `1` if `precip[t+1,c] > q95_all[c]`, `0` if valid and not exceeded, `-1` if invalid.

### 11.2 Validity

A sample is valid only if:

```text
valid(t, c) = eligible_target_mask[c]
              & target_observation_valid(t+1, c)
              & all(target_observation_valid(t-6..t, c))
```

`target_observation_valid` is defined in §9.3. `eligible_target_mask` already includes polygon membership, land and hard eligibility criteria.

For spatial patches, missing **neighbouring context** cells are allowed and represented by `context_mask=0`; they do not invalidate the sample. The target cell's own seven-day history must be valid.

Invalid samples are stored with `labels=-1` and `valid=False`. Never treat a missing target as 0. Any polygon target failing land is recorded in `target_land_conflicts` and investigated; it is not silently removed from the 158-cell record.

### 11.3 Output

```text
data/processed/imerg_v07_manabi_labels.npz
```

Arrays are defined in `docs/dataset_design.md` §8.4.

### 11.4 Distribution report

Compute and save:

- positives/negatives/invalid counts per split;
- prevalence per cell and per year;
- cells with zero positives in train or test;
- monthly/seasonal prevalence;
- comparison of `q95_all`, `q90`, `q99` and `q95_wet` prevalence;
- comparison of `count > 0`, `>=12`, `>=24` sensitivity.

Do not drop cells solely because test positives are sparse; report them and aggregate metrics appropriately.

---

## 12. Splits

### 12.1 Chronological split

| Partition | Label dates | Sample day \(t\) (input end) |
|---|---|---|
| Train | 1998-01-08 → 2017-12-31 | 1998-01-07 → 2017-12-30 |
| Purge | 2018-01-01 → 2018-01-07 | — |
| Validation | 2018-01-08 → 2021-12-31 | 2018-01-07 → 2021-12-30 |
| Purge | 2022-01-01 → 2022-01-07 | — |
| Test | 2022-01-08 → 2025-09-30 | 2022-01-07 → 2025-09-29 |

Each sample at day \(t\) uses input window \(t-6 \ldots t\) and label date \(t+1\).

Expected sample days: train 7,298; validation 1,454; test 1,362; total 10,114.

### 12.2 Leakage assertions

Abort if any of the following fails:

- `max(train input end) < min(validation input start)`;
- `max(validation input end) < min(test input start)`;
- `max(train label dates) < min(validation label dates)`;
- `max(validation label dates) < min(test label dates)`;
- no sample day appears in two partitions;
- no label date appears in two partitions;
- thresholds were computed only on train label dates;
- scalers were computed only on train dates;
- no test date contributes to threshold or scaler fitting;
- no CHIRPS or V07C/V08 data are present in the training arrays.

With the table above: train input end = 2017-12-30; validation input start = 2018-01-01; validation input end = 2021-12-30; test input start = 2022-01-01. Train label end = 2017-12-31; validation label start = 2018-01-08; validation label end = 2021-12-31; test label start = 2022-01-08. The input-window and label-date inequalities hold.

### 12.3 Spatial blocks

- Assign each of the 158 target cells to 4 contiguous latitude bands by default; 5 bands are a sensitivity.
- Merge blocks with fewer than 20 training positives.
- Use leave-one-block-out within training years only.
- Apply a 3-cell buffer around the held-out block; exclude buffer cells from training for that fold.
- Save block IDs in `data/processed/imerg_v07_manabi_spatial_blocks.npz` or JSON.
- Assert that no training target cell lies within 3 cells of a held-out validation cell.

Geometry-only check: 4 blocks give 39–40 holdout cells and 63–89 training cells after the buffer; 5 blocks give 31–32 holdout cells and 64–95 training cells. These counts are before threshold/observation eligibility exclusions, so final folds will be smaller. Positive counts are unknown until labels exist; folds with <20 positives must be merged or reported as unstable.

Do not use random cell splits. Overlapping 7 × 7 patches make random splits leak.

---

## 13. PyTorch export

### 13.1 Shared preprocessing

Two scalers are required:

- **MLP scaler:** fit on training valid target-cell values only.
- **Spatial scaler:** fit on training valid land context cells in the 29 × 21 crop, including target and non-target land cells.

For both:

- apply `log1p` then z-score;
- exclude ocean, outside-crop, missing and validation/test values;
- never normalise the mask channel;
- save both scalers in `data/processed/imerg_v07_manabi_scaler.json` with explicit scope and checksum.

Apply to model inputs only. Labels and thresholds remain in raw mm/day.

### 13.2 MLP dataset

- Input `(7,)`.
- Drop samples with any missing target-cell input day.
- No mask channel.
- Return `x`, `y`, `valid`, `cell_id`, `date`.

### 13.3 Patch dataset

- Input `(7,2,7,7)`: channel 0 = transformed precipitation, channel 1 = context mask.
- Target cell at `(3,3)`.
- Generate patches lazily from the in-memory `(T,29,21)` arrays.
- No padding is expected; abort if a target patch leaves the crop.
- Set missing entries to 0 after transformation; set context mask to 0.
- Do not materialise all patches: the 2-channel set is ~4.08 GiB.

### 13.4 Dataloader smoke test

Before model work, verify:

- MLP batch `(B,7)`;
- CNN batch `(B,14,7,7)` after time-and-channel reshape;
- CNN-LSTM/ConvLSTM batch `(B,7,2,7,7)`;
- no NaN/Inf;
- mask channel has both 0 and 1 values for coastal patches;
- labels and `valid` are consistent, and `labels == -1` exactly where `valid == False`;
- train/validation/test batches contain only their partition dates.

No training is performed in this task.

---

## 14. Baselines and evaluation

### 14.1 Diagnostic baselines

These are not trained models.

**Persistence**

- `y_hat(t+1,c) = 1` if last observed `P_t(c) > q95_all(c)`, else 0.
- Exclude samples where `P_t(c)` is missing.

**Climatology**

- `p_c = mean(y | train, valid)` per cell.
- Predict constant `p_c` for every valid sample of that cell.
- Never use validation/test frequencies.

Evaluate both on exactly the same valid rows as the models.

### 14.2 Metrics

- Primary: **Average Precision (AP)**, the step-wise precision-recall area. Do not substitute trapezoidal PR-AUC silently.
- Also: recall, precision, F1 at the frozen operating threshold.
- Secondary: ROC-AUC.
- Brier score only for calibrated probabilities; otherwise log loss or omit Brier.

Select the operating threshold on training/validation data only, freeze it before test, and never tune it on test. Record in the evaluation report: the threshold value, the split and dates used to select it, the selection metric, the selection date, and a checksum or immutable record of the frozen threshold. Report per-split and per-cell metrics with block-wise uncertainty. Do not claim model superiority before running experiments.

---

## 15. Acceptance criteria

The pipeline is accepted when:

1. The version gate records V07-only and the exact collection ID.
2. The corrected single-date DAP4 test passes with data shape `(1,21,29)`, explicitly retrieved coordinates `lat (29,)`, `lon (21,)`, `time (1,)`, ascending `lat -2.15 → 0.65`, preserved fill sentinels, `precipitation_cnt` as unmasked `int8` in `0..48`, and the transformed array descending `0.65 → -2.15`.
3. The 100-date smoke test passes with HTTP 200 for every request.
4. The full index contains 10,135 unique dates and a documented missing-date list.
5. Per-year files pass shape, coordinate, unit and checksum validation.
6. The combined time series has `(10135,29,21)` arrays, `polygon_target_count == 158`, a verified `land_mask`, `eligible_target_count <= 158`, and a stored `context_mask`; any `target_land_conflicts` are reported and investigated.
7. Thresholds are train-only, frozen, checksummed, and use `q95_all` with explicit exclusion reasons; bootstrap blocks are built on the daily calendar.
8. Labels have 10,114 sample days; `labels=-1` exactly where `valid=False`.
9. Chronological input-window and label-date separation assertions pass, and spatial leakage assertions pass.
10. PyTorch datasets load the expected batch shapes with no NaNs and separate scalers.
11. The dataset card records all provenance, land-mask source, checksums and caveats.
12. The project owner approves the generated dataset before model training.

---

## 16. Failure modes and responses

| Symptom | Likely cause | Response |
|---|---|---|
| HTTP 401/403 | Bad credentials, EULA not accepted | Fix auth/EULA; do not retry blindly |
| HTTP 302 to login | Session expired | Re-authenticate |
| HTTP 400 DAP2 error | `.dds` endpoint used | Use `.dap.nc4` DAP4 |
| HTTP 429 | Rate limit | Back off; reduce workers |
| HTTP 500/503 | Server transient | Retry with backoff |
| Wrong shape | Index/version mismatch | Abort; re-check corrected indices |
| Wrong coordinates | Shifted crop | Abort; fix indices |
| Missing granule | CMR/product gap | Log; exclude affected windows |
| Duplicate granule | CMR duplication | Abort; investigate |
| Unit mismatch | Wrong variable/product | Abort |
| Target count ≠ 158 | Boundary/grid mismatch | Abort; re-rasterise |
| Target cell not land | Polygon/land-mask mismatch | Report and exclude; investigate |
| Land mask missing | Source not approved | Stop; do not generate patches |
| Threshold instability | Sparse cell | Exclude or pool; document |
| V08 appears | Version transition | Stop; re-baseline; never mix |

---

## 17. Security and reproducibility

- Store credentials only in `%USERPROFILE%\_netrc` or session environment variables.
- Do not write tokens, passwords or `_netrc` contents to logs or JSON.
- Record the CMR query timestamp, collection ID, version, DOI and granule count.
- Record SHA-256 checksums for per-year files, combined arrays, thresholds and land mask.
- Pin the Python environment and package versions in the dataset card.
- Keep the existing audit files unchanged.

---

## 18. Out of scope

- Model training or hyperparameter search.
- Flood, damage or impact labels.
- CHIRPS training data.
- API, Docker, Kubernetes, AWS Lambda.
- Operational real-time ingestion.
- Gauge validation.
- V08 data until a V08 Final collection is registered and the design is re-baselined.

---

## 19. Decision

**CONDITIONAL GO** for pipeline implementation.

The pipeline is ready to implement after owner approval, an approved land-mask source, the corrected single-date DAP4 test with explicit coordinate retrieval and fill preservation, and the 100-date smoke test. The full download must not start until those conditions pass. No blocking technical issue was found, but the land mask and location-correct/coordinate-validated test are hard prerequisites.

---

## Appendix A — Planned entry points

The implementation may expose these commands (names are illustrative until code is written):

```powershell
# 1. Version gate + CMR index
& 'D:\Temp\opencode\venv311\Scripts\python.exe' src\build_imerg_dataset.py --version-gate

# 2. Corrected single-date test
& 'D:\Temp\opencode\venv311\Scripts\python.exe' src\build_imerg_dataset.py --smoke-test 1

# 3. 100-date smoke test
& 'D:\Temp\opencode\venv311\Scripts\python.exe' src\build_imerg_dataset.py --smoke-test 100

# 4. Full bbox download with per-year checkpoints
& 'D:\Temp\opencode\venv311\Scripts\python.exe' src\build_imerg_dataset.py --download

# 5. QC + combine
& 'D:\Temp\opencode\venv311\Scripts\python.exe' src\build_imerg_dataset.py --qc

# 6. Thresholds + labels + splits
& 'D:\Temp\opencode\venv311\Scripts\python.exe' src\build_imerg_dataset.py --labels --splits

# 7. Dataset smoke test (no training)
& 'D:\Temp\opencode\venv311\Scripts\python.exe' src\build_imerg_dataset.py --verify-dataset
```

No command in this appendix is executed by this design task.

## Appendix B — Evidence from the design phase

- CMR: only `GPM_3IMERGDF` V07, 10,135 granules, 1998-01-01 → 2025-09-30.
- OPeNDAP DAP4: HTTP 200, 26,622 bytes, `(1,17,25)` for the earlier 25 × 17 request using original DAP4 `lat 880..904`; location-correct 29 × 21 test pending.
- Corrected crop: 29 × 21; original DAP4 lat `878..906`, descending storage lat `893..921`, lon `988..1008`; 158 target cells. These are hypotheses from the local V07B granule, not observed DAP4 results.
- Local V07B evidence: `lat[878]=-2.15`, `lat[906]=0.65`; `lon[988]=-81.15`, `lon[1008]=-79.15`; `precipitation` is masked float32 with `_FillValue=-9999.9`; `precipitation_cnt` is unmasked `int8` in `0..48` with no `_FillValue`.
- Target-mask-only full 7 × 7 neighbourhoods: 2/158. Provisional CHIRPS land proxy: 90/158; CHIRPS is sensitivity only, not the primary land mask.
- Existing audit sample: `data/processed/imerg_manabi_sample.npz` (25 × 17); do not overwrite.
