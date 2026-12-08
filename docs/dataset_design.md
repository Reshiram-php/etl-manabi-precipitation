# Dataset Design — Manabí Extreme Rainfall Prediction

**Task:** Task 02 — Dataset Design Review and Corrections  
**Version:** 1.1  
**Date:** 2026-11-30  
**Status:** Corrected design; implementation blocked pending owner approval and a verified land mask. Pipeline not started.  
**Primary source:** NASA GPM IMERG Final Run Daily V07 (`GPM_3IMERGDF`)  
**Project directory:** `D:\manabi-flood-prediction`

---

## 1. Purpose and scope

This document specifies a reproducible dataset for predicting whether a land grid cell in Manabí, Ecuador, will experience **extreme daily precipitation on the following UTC calendar day**, using the previous seven days of IMERG observations.

For a target cell \(c\) and sample day \(t\):

- **Input:** seven consecutive daily precipitation maps, \(P_{t-6}, \ldots, P_t\).
- **Target:** \(y_{t+1}(c) = 1\) if \(P_{t+1}(c) > q95\_all(c)\), otherwise \(0\).
- **Framing:** a retrospective statistical one-day-ahead prediction based on satellite precipitation. It is **not** a flood, overflow, damage or impact model, **not** an operational warning system, and **not** numerical weather prediction (NWP).

In scope:

- IMERG Final Daily V07 as the primary source.
- Two dataset representations: per-cell MLP and spatial-temporal patches.
- Separate target and land masks, label engineering, chronological/spatial splitting, QC and PyTorch-compatible export.
- Storage and download planning for a Colab-Free-compatible workflow.

Out of scope:

- Model training.
- Full historical global download.
- Flood, damage or impact labels.
- CHIRPS training data (CHIRPS `rnl` remains a separate comparison dataset).
- API, Docker, Kubernetes or AWS Lambda.
- Operational forecasting or real-time ingestion.

SNGRE/CONALI is used only for the official administrative boundary. It is not a supervised label, a causal validation source, or an impact target.

---

## 2. Source and version resolution

### 2.1 CMR evidence (executed 2026-11-30 local; 2026-12-01 UTC)

The NASA Common Metadata Repository (CMR) was queried directly:

```text
https://cmr.earthdata.nasa.gov/search/collections.json?short_name=GPM_3IMERGDF
```

Result: **only V07** is registered.

| Field | V07 value |
|---|---|
| Short name | `GPM_3IMERGDF` |
| Version | `07` |
| Collection concept ID | `C2723754864-GES_DISC` |
| DOI | `10.5067/GPM/IMERGDF/DAY/07` |
| Temporal extent | `1998-01-01T00:00:00Z` → `2025-09-30T23:59:59.999Z` |
| Granule count | **10,135** |
| Latest granule | `GPM_3IMERGDF.07:3B-DAY.MS.MRG.3IMERG.20250930-S000000-E235959.V07B.nc4` |
| Latest granule ID | `G3993405945-GES_DISC` |
| Latest granule size (CMR) | 30.97 MiB |

A CMR query for `keyword=IMERG&version=08` returned **no collections** as of the execution date.

### 2.2 V07 → V08 transition

Official NASA sources:

- IMERG V08 transition schedule (2026-04-28):  
  <https://gpm.nasa.gov/data/news/imerg-v08-transition-schedule>
- Update to the IMERG V08 transition schedule (2026-08-06):  
  <https://gpm.nasa.gov/data/news/update-imerg-v08-transition-schedule-aug-2026>
- NASA Earthdata alert (2026-05-22):  
  <https://www.earthdata.nasa.gov/data/alerts-outages/transition-gpm-imerg-products-v08>

Key facts:

- V07 Final ends **2025-09-30** because its parent products (GPROF, CORRA) are moving to V08.
- V08 Final is planned as a full retrospective reprocessing from **January 1998** to the present, with the usual ~4-month latency.
- As of the 2026-08-06 update, NASA says V08 Final is **more likely in fall 2026**; the Early/Late switch is expected **no sooner than winter 2026**.
- V07 Early and Late are in **hybrid V07C** mode (V07 algorithm + GPROF V08 input) and are **not** part of this dataset.
- As of the execution date, **V08 Final is not available in CMR**.

### 2.3 Version strategy

**Use V07 Final only, pinned to version `07` and collection `C2723754864-GES_DISC`, covering 1998-01-01 → 2025-09-30.**

Rules:

1. Do **not** mix V07 Final with V07C Early/Late or with V08.
2. Do **not** extend the primary dataset beyond 2025-09-30 with a different run.
3. At pipeline start, repeat the CMR version check. If a V08 Final collection is registered:
   - stop the V07 pipeline;
   - re-baseline to V08 for the full record;
   - recompute thresholds, labels and checksums;
   - update this document and the dataset card.
4. If V08 is released while a V07 download is in progress, do not switch mid-stream. Either complete and keep the V07 dataset as a frozen artifact, or restart cleanly with V08. Never concatenate versions.
5. V08 changes all values from 1998 onward; V07 and V08 climatologies/thresholds are not interchangeable.

### 2.4 Variables, units and format

V07 daily files are NetCDF-4 (`.nc4`). Relevant variables:

| Variable | Units | Role |
|---|---|---|
| `precipitation` | mm/day | Primary precipitation estimate |
| `precipitation_cnt` | count (0–48) | Number of valid half-hourly retrievals |
| `precipitation_cnt_cond` | count (0–48) | Retrievals with precipitation ≥ 0.01 mm/hr |
| `MWprecipitation` | mm/day | Microwave-only estimate; not used in v1 |
| `MWprecipitation_cnt` | count | Microwave sample count; not used in v1 |
| `randomError` | mm/day | Error estimate; optional QC, not used in v1 |
| `lat`, `lon` | degrees | Coordinates |
| `time` | days since 1980-01-06 | Time coordinate |

Float variables use `_FillValue = -9999.900390625` (the float32 representation of -9999.9). The daily `precipitation` is the mean mm/hour multiplied by 24; it is a rate expressed as mm/day, not a simple sum of half-hourly totals in under-sampled cells.

`precipitation_cnt` is the number of valid half-hourly retrievals. It is a sampling/coverage indicator, **not** a guarantee of precipitation accuracy.

**Fill-value handling:** NetCDF4 returns `precipitation` as a masked array. `np.asarray()` drops the mask; do not use it on the raw variable. Preserve the sentinel explicitly with `np.ma.filled(masked_array, fill_value)`, where `fill_value` is read from the variable's `_FillValue` attribute. The stored `precip` array keeps `-9999.9` and QC applies the validity mask later. In the local V07B granule, `precipitation_cnt` is `int8`, has no `_FillValue`, and ranges `0..48`; assert its dtype, shape, absence of a mask and range before casting. If DAP4 returns a mask for `precipitation_cnt`, stop and investigate rather than silently filling it.

### 2.5 Verified OPeNDAP subsetting path and correction

CMR exposes an OPeNDAP service link per granule:

```text
https://opendap.earthdata.nasa.gov/collections/C2723754864-GES_DISC/granules/<granule-ur>
```

A read-only smoke test with an authenticated Earthdata session (`earthaccess.login(strategy="netrc")` and `earthaccess.get_session()`) confirmed:

- DAP2 (`.dds`) fails because the file contains `Int8` variables.
- DAP4 NetCDF-4 response (`.dap.nc4`) works.
- The request returned **HTTP 200**, **26,622 bytes**, with `precipitation` and `precipitation_cnt` each shaped `(1, 17, 25)`.

**Index-space correction:** the file stores `lat` in **ascending** order (`-89.95 → 89.95`) and `lon` in ascending order (`-179.95 → 179.95`). DAP4 indices therefore refer to the original ascending axes, not to the north-up descending array used for storage.

The earlier request used `lat 880..904`. In the original ascending axis these are `-1.95 → 0.45`, which is the **old 25 × 17 sample crop**; that request was location-correct for that crop. The earlier design incorrectly described those indices as descending. The new 3-cell-context crop in original ascending indices is:

```text
precipitation[0:1:0][988:1:1008][878:1:906];
precipitation_cnt[0:1:0][988:1:1008][878:1:906]
```

This CE requests only the two data variables; it does **not** explicitly request `lat`, `lon` or `time`. Do not assume those coordinates are present in the response. A separate coordinate CE, treated as a hypothesis until validated, is:

```text
lat[878:1:906];lon[988:1:1008];time[0:1:0]
```

If DAP4 rejects or omits that coordinate request, request the full `lat`, `lon` and `time` variables and slice them locally. In all cases, assert `lat.shape == (29,)`, `lon.shape == (21,)`, `time.shape == (1,)`, the expected ascending coordinate values, and that `time` matches the granule date. The original indices `878..906` and `988..1008` remain documented hypotheses that must be confirmed with real DAP4 data.

The data response is `(1, 21, 29)` with `lat` ascending `-2.15 → 0.65`. Preserve the fill sentinel and mask before transforming:

```python
import numpy as np

ds.set_auto_maskandscale(True)
var = ds["precipitation"]
fill = np.float32(var.getncattr("_FillValue"))
precip = np.ma.filled(var[0], fill).T[::-1, :]   # (29, 21), lat descending

cnt_raw = ds["precipitation_cnt"][0]
assert cnt_raw.dtype == np.int8
assert not np.ma.is_masked(cnt_raw)
count = np.ma.getdata(cnt_raw).T[::-1, :]        # (29, 21), lat descending
```

`np.ma.filled` preserves the original `_FillValue` numerically; the QC stage then converts it to an invalid observation. Do not use `np.asarray()` on the raw masked variable.

A new single-date location-correct request must pass before the pipeline is approved. It was **not** executed during this review.

---

## 3. Spatial domain, masks and crop

### 3.1 Boundary

Official CONALI/SNGRE Manabí polygon (`dpa_provin=13`, `dpa_anio=2026`):

- Geometry: Polygon, 148,598 vertices.
- Bbox: lon `-80.91259192091321` → `-79.40500991704243`; lat `-1.9474042820244863` → `0.38180639197199706`.

The administrative polygon is a **target boundary**, not a land/ocean mask.

### 3.2 IMERG grid and corrected crop

The IMERG 0.1° global grid is 3600 × 1800 with cell centres:

- lon: `-179.95` → `179.95` (ascending, 0.1° spacing)
- lat: `-89.95` → `89.95` (ascending in the file; flipped to north-up descending for storage)

The **centre-in-polygon** target cells occupy:

- original ascending latitude indices `881..903` → `-1.85 → 0.35`
- descending storage latitude indices `896..918` → `0.35 → -1.85`
- global longitude indices `991..1005` → `-80.85 → -79.45`

A 7 × 7 patch needs three cells of context on every side. The minimal crop that contains all 158 targets plus three context cells is:

- original DAP4 latitude indices `878..906` → 29 rows, `-2.15 → 0.65`
- descending storage latitude indices `893..921` → 29 rows, `0.65 → -2.15`
- longitude indices `988..1008` → 21 columns, `-81.15 → -79.15`
- stored shape: **29 × 21** (lat × lon), 609 cells

The previous **25 × 17** crop has original DAP4 latitude `880..904` and descending storage latitude `895..919`, with longitude `990..1006`. It has only a **one-cell** buffer around the target extremes. It does **not** provide three cells of context for all target patches. It remains the shape of the existing audit sample `data/processed/imerg_manabi_sample.npz`, which must not be overwritten; the production crop is 29 × 21.

If the `all_touched=True` sensitivity target mask is used (204 cells), the required context crop would be 30 × 22 (original DAP4 latitude `877..906`, descending storage latitude `893..922`, longitude `987..1008`). The primary design remains the 158-cell centre-in-polygon target mask and the 29 × 21 crop.

### 3.3 `polygon_target_mask`

`polygon_target_mask` identifies cells whose **centre falls inside the official Manabí polygon**. It preserves the original target universe.

- **158** target cells of the 609-cell crop; store `polygon_target_count = 158`.
- `all_touched=True` gives 204 cells; this is a sensitivity mask only, not the primary target set.
- `polygon_target_mask` is **not** a land mask and must not be used to decide whether context cells are land.
- It is not the final training mask. Eligibility is applied separately.

### 3.4 `land_mask`, `eligible_target_mask` and `context_mask`

`land_mask` identifies verified land cells. It is separate from `polygon_target_mask`.

- A land cell **outside** the provincial boundary may be valid context.
- A cell outside the province is not automatically invalid context.
- An ocean cell is not valid context.
- The provincial polygon cannot reliably distinguish land from ocean at the coast.

`eligible_target_mask` is the final target mask:

```text
eligible_target_mask = polygon_target_mask
                       & land_mask
                       & cell_eligibility
```

`cell_eligibility` is the per-cell rule in §6.2 and §6.4: at least 1,000 valid training label days, at least 100 wet days, and `q95_all >= 1.0 mm/day`. Because thresholds are not available until the data pipeline runs, `eligible_target_mask` cannot be finalised in Task 02.

- Store both `polygon_target_mask` and `eligible_target_mask`; never replace the 158-cell record with a smaller mask silently.
- Store `eligible` `(158,)`, `exclusion_reason` `(158,)` and `target_land_conflicts` (cell IDs where a polygon target is not land).
- If any polygon target is classified as ocean/non-land, record it in `target_land_conflicts`, report it, and investigate the boundary/land-mask mismatch. Do not silently drop it or change the expected 158 count.
- The expected eligible count is **≤ 158** and must be reported after threshold computation.

**Current repository status:** no authoritative land polygon/raster was found in the repository. The official Manabí polygon is not a land mask. The existing CHIRPS v3 GeoTIFFs use `-9999` for ocean/non-land and can provide a **provisional 0.05° land proxy**, but CHIRPS is a precipitation product, not an authoritative land-mask source.

A read-only provisional check using the three existing CHIRPS sample days (a cell is land if all three days are valid) gave:

- 444 of 609 crop cells classified as land; 165 as ocean/non-land.
- all 158 target cells classified as land.
- **90 of 158** target cells have a full 7 × 7 land proxy neighbourhood.
- **152 of 158** have a full 3 × 3 land proxy neighbourhood.

These are **provisional proxy results**, not the final land-mask counts. The target-mask-only counts are **2 of 158** (7 × 7) and **84 of 158** (3 × 3); those are not land-mask counts.

A verified land mask is required before patch generation. Acceptable alternatives, in order of preference:

1. An official Ecuador land/coastline layer with a compatible open licence.
2. Natural Earth 10m land polygons (public domain) rasterised to the IMERG grid.
3. GSHHG/GSHHS coastline polygons (check licence and resolution).
4. ESA WorldCover or another land-cover product with an explicit water class (check licence and date).
5. CHIRPS `-9999` land proxy only as a **sensitivity** mask, never as the primary land mask.

The selected source, version, resolution, licence, rasterisation rule and checksum must be recorded. The mask must be inspected visually at the coast and around islands.

`context_mask` is the daily validity of a context cell:

```text
context_mask(t, cell) = land_mask(cell)
                        & inside_crop(cell)
                        & isfinite(precip(t, cell))
                        & (precip(t, cell) != fill)
                        & (precip(t, cell) >= 0)
                        & (count(t, cell) > 0)
```

`polygon_target_mask` defines the target universe; `eligible_target_mask` defines which targets enter the primary dataset; `context_mask` defines which neighbouring observations can enter a patch. They must never be conflated.

### 3.5 Five distinct spatial states

| State | `polygon_target_mask` | `land_mask` | Observation | Use |
|---|---:|---:|---|---|
| Outside province, land | 0 | 1 | valid | Valid context; not a target |
| Ocean | 0 | 0 | any | Mask 0; never dry land |
| Land outside province | 0 | 1 | valid | Valid context; not a target |
| Outside available crop | 0 | unknown | any | Mask 0; must not occur for target patches after recrop |
| Missing temporal observation | target may be 1 | 1 | missing | Context mask 0 for that day; target sample invalid if target cell |

With the corrected 29 × 21 crop, no target 7 × 7 patch should extend outside the crop. If one does, the crop or index mapping is wrong and the pipeline must abort.

### 3.6 Why a validity mask is still required

The earlier **2 of 158** figure counted only cells that are themselves targets. That is not a land count. Under the provisional CHIRPS land proxy, **90 of 158** target cells have a full 7 × 7 land neighbourhood, and **68 of 158** still have some ocean/non-land context. A precipitation-only patch would represent those cells as zeros, indistinguishable from true dry land.

A context-validity mask is therefore still **necessary**, not an unnecessary extra channel. It must encode land and observation validity separately from the target mask.

---

## 4. Time domain

- Product coverage: **1998-01-01 → 2025-09-30**, 10,135 days.
- First usable sample day \(t\): **1998-01-07** (input 1998-01-01..07; label 1998-01-08).
- Last usable sample day \(t\): **2025-09-29** (input 2025-09-24..30; label 2025-09-30).
- After the 7-day initial warm-up and the two 7-day purge gaps, the design has **10,114 sample days** and **1,598,012 potential target-cell samples** before missing-data and eligibility exclusions.
- No interpolation, forward-fill or synthetic dates. A missing date breaks any window that needs it.

---

## 5. Dataset representations

### 5.1 MLP representation

- Shape: **`(7,)`** precipitation values for one target cell, days \(t-6..t\).
- Static features: **none in v1**. Latitude/longitude are not used because thresholds are per-cell and the model is evaluated per-cell; they add little and risk overfitting. Elevation may be added later only with a verified DEM and a documented ablation.
- Missing input: if any of the seven target-cell days is missing/invalid, **drop the sample**. Do not impute with zero.
- Preprocessing: `log1p` then z-score, fitted on **training valid target-cell values only**.
- Raw-value standardisation is an ablation.

Optional extension if static features are approved later: append \(F\) features to give `(7+F,)`; store feature names, units and scaler parameters.

### 5.2 Spatial-temporal representation

- Seven consecutive daily maps.
- 7 × 7 patch centred on the target cell, extracted from the 29 × 21 crop.
- Canonical precipitation tensor: **`(7, 1, 7, 7)`**.
- Context-validity mask: **`(7, 1, 7, 7)`**, where 1 = valid land observation and 0 = ocean, outside crop, or missing.
- Recommended model-ready tensor: **`(7, 2, 7, 7)`** = transformed precipitation + context-validity mask.
- Target cell is at patch index `(3, 3)`.
- With the 29 × 21 crop, every target patch is fully inside the crop; no padding is expected. If padding occurs, abort and fix the crop/index mapping.

The literal `(7,1,7,7)` specification is satisfied by the precipitation component. The second channel is the context-validity mask required by the coastal finding. If the project owner requires a strict one-channel input, the alternative is a precipitation-only `(7,1,7,7)` tensor with masked loss; that alternative is **not recommended** because it introduces coastal context bias.

### 5.3 Missing-value semantics

For model arithmetic only:

- Missing/ocean/outside-crop precipitation is set to 0 in the precipitation channel.
- The mask channel is set to 0 for those cells.
- A true dry land cell has precipitation 0 and mask 1.
- For spatial models, the transform is applied to valid land values; missing entries are set to 0 **after** transformation, and the mask channel is 0. The mask disambiguates a sentinel 0 from a valid transformed value of 0.

For labels and statistics, missing is **never** zero. Labels and thresholds use only valid land observations.

### 5.4 Model tensor handling

All models are binary classifiers producing one logit per target cell.

**MLP**

- Input `(B, 7)`.
- Architecture: dense hidden layers → one logit.
- No mask channel; samples with missing target-cell input are dropped.

**CNN 2D**

- Input `(B, 7, 2, 7, 7)`.
- Reshape time and channel into channels: `(B, 14, 7, 7)` (time-major: precipitation and mask for each day).
- Conv2d stack → global average pool → dense → logit.
- Time is treated as channels; temporal order is preserved by channel order.

**CNN-LSTM**

- Input `(B, 7, 2, 7, 7)`.
- Shared CNN encoder applied to each day: reshape to `(B*7, 2, 7, 7)`, encode to `(B*7, F)`, reshape to `(B, 7, F)`.
- LSTM over the 7 steps → last hidden state → dense → logit.

**ConvLSTM**

- Input `(B, 7, 2, 7, 7)`.
- ConvLSTM2d over time; take the last hidden state `(B, C, 7, 7)`.
- 1 × 1 convolution → `(B, 1, 7, 7)`; select the centre cell `(3,3)` → logit.

A precipitation-only `(B, 7, 1, 7, 7)` variant is possible only if the owner explicitly accepts the coastal-context limitation described in §3.6.

Persistence and climatology are non-trained diagnostic references only.

---

## 6. Label engineering

### 6.1 Primary label: `q95_all`

For each target cell \(c\) and label day \(t+1\):

\[
y_{t+1}(c) = \mathbf{1}\left[P_{t+1}(c) > q95\_all(c)\right]
\]

- `q95_all(c)` is the 95th percentile of **all valid daily precipitation values at cell c over training label dates only** (1998-01-08 → 2017-12-31).
- The comparison is strict `>`.
- Thresholds are computed once, frozen, and saved with a checksum before validation/test evaluation.
- Test years are never used to compute or adjust thresholds.
- `q95_all` is not automatically replaced by `q95_wet`.

### 6.2 Minimum observations and reliability

Hard criteria for a cell to receive a primary per-cell threshold:

- At least **1,000 valid training label days** (training period has 7,305 days).
- At least **100 wet days**, where a wet day is \(P \ge 1.0\) mm/day.
- `q95_all >= 1.0 mm/day`.

At least 20 valid days in each calendar month is a **diagnostic**, not a hard requirement.

Coherence and limitations:

- `q95_all` uses all valid days, not only wet days, so the 100-wet-day criterion is a guard for having enough wet-tail support; it does not change the percentile definition.
- With 1,000 valid days, only ~50 observations exceed the 95th percentile; the threshold can be unstable. The 7,305-day training period normally gives ~365 exceedances, but missing data reduce this.
- A cell that passes 1,000 valid days but has few wet days may still have `q95_all < 1 mm/day`; it is excluded by the wet-day guard.
- The 20-valid-days-per-month diagnostic detects seasonal holes; it is not used to exclude cells automatically.

Reliability diagnostics:

- **Moving block bootstrap** with block length **7 days**, 1,000 resamples; report 2.5/97.5 percentiles of `q95_all`.
- Blocks are contiguous calendar-day windows on the daily training timeline, not windows over a compressed vector of valid observations.
- Missing dates remain in place. Do not delete missing days or concatenate valid observations across gaps; this preserves the precipitation/validity correspondence.
- Use circular block starts over the full training calendar, wrapping from the last day to the first. Do not truncate blocks at the series ends. If a resampled block contains no valid observation, redraw it and record the count.
- Each resample concatenates calendar blocks with missing slots retained, then computes `q95_all` from the valid values in that resample.
- Sensitivity block lengths: **14 and 30 days**, using the same calendar and edge rule.
- Compare `q95_all` computed on 1998–2007 vs 2008–2017.
- Flag a cell if the bootstrap CI half-width exceeds 20% of `q95_all`, or if the first/second-decade relative difference exceeds 25%.
- Flagged cells remain in the dataset but are reported; a pooled/regional-threshold sensitivity is run.

An ordinary i.i.d. day bootstrap is not the primary method because daily precipitation is temporally autocorrelated and extreme events cluster. The moving block bootstrap preserves short-range dependence but is not a full spatio-temporal model; block length is a sensitivity parameter.

### 6.3 Alternative thresholds

Sensitivity experiments, not replacements for the primary label:

- `q90` — more positives, lower severity.
- `q99` — fewer positives, higher severity.
- `q95_wet` — 95th percentile over wet days only (\(P \ge 1.0\) mm/day).

The primary target remains `q95_all`. `q95_wet` is a sensitivity and a diagnostic for dry cells, not a substitute for an ineligible cell.

### 6.4 Ineligible cells and wet-day guard

A cell is **excluded from the primary target set** and reported if any hard criterion fails:

- fewer than 1,000 valid training label days;
- fewer than 100 wet days;
- `q95_all < 1.0 mm/day`.

The exclusion reason must be stored. Do **not** silently replace `q95_all` with `q95_wet`. A `q95_wet` sensitivity may be reported for excluded cells, but those cells are not part of the primary dataset.

### 6.5 Missing-target handling

A sample is **valid** only if all of the following hold:

```text
valid(t, c) = eligible_target_mask(c)
              & target_observation_valid(t+1, c)
              & all(target_observation_valid(t-6..t, c))
```

`target_observation_valid(t, c)` means: `land_mask(c)` is 1, `precipitation(t,c)` is finite and not `_FillValue`, `precipitation(t,c) >= 0`, and `precipitation_cnt(t,c) > 0`.

- `eligible_target_mask` already includes `polygon_target_mask`, `land_mask` and the hard criteria in §6.4.
- A polygon target that fails `land_mask` is a `target_land_conflict`: record it, report it, and investigate the boundary/land-mask mismatch. Do not silently drop it or change the 158-cell record.
- Missing observations in **neighbouring context cells** do **not** invalidate the sample. They are represented by `context_mask` and masked in the patch.
- The MLP and spatial models use the same `valid` definition: all seven target-cell input days must be valid.

Invalid samples are excluded from loss and metrics. Their label value is **-1**, never 0.

### 6.6 Expected prevalence

At a per-cell `q95_all`, the nominal positive rate is ~5% before missing-data and eligibility exclusions. With 158 cells and 10,114 sample days, the nominal maximum is ~79,900 positives. Actual counts must be computed per split, cell and year. The effective sample size is smaller because of spatial and temporal autocorrelation; report block-wise uncertainty.

### 6.7 Diagnostic baselines

Baselines are **not trained models** and must use the same valid samples as the models.

**Persistence baseline**

- Predict `y_hat(t+1, c) = 1` if the last observed day \(P_t(c)\) exceeds the frozen `q95_all(c)`, else 0.
- If \(P_t(c)\) is missing, the baseline prediction is undefined and the sample is excluded from baseline metrics.
- No future information is used.

**Climatology baseline**

- For each cell, compute the training-period extreme frequency \(p_c = \text{mean}(y \mid \text{train, valid})\).
- Predict a constant probability \(p_c\) for every valid sample of that cell.
- Do not use validation/test frequencies.

Both baselines are evaluated on exactly the same valid `(sample_day, cell)` rows as the models. Report coverage and the number of excluded rows.

### 6.8 Evaluation metrics

The primary metric is **Average Precision (AP)**, the step-wise area under the precision-recall curve, because positives are rare. Do not describe it as trapezoidal PR-AUC; trapezoidal interpolation is a different estimator and must not be substituted silently.

Also report:

- Recall at the frozen operating threshold.
- Precision.
- F1.
- ROC-AUC as a secondary metric.
- Brier score only if the model output is a calibrated probability; otherwise report log loss or omit Brier.

The operating threshold for precision, recall and F1 is selected on training/validation data only, then frozen **before** test evaluation. It is never tuned on test. Record in the evaluation report: the threshold value, the split and dates used to select it, the selection metric, the selection date, and a checksum or immutable record of the frozen threshold. Report AP per split and per cell, plus block-wise uncertainty. Do not claim that a model will beat the baselines before running the experiments.

---

## 7. Temporal and spatial splitting

### 7.1 Chronological partitions

Partition by **label date**, with a 7-day purge between partitions. Each sample at day \(t\) uses the input window \(t-6 \ldots t\) and the label at \(t+1\); the purge gaps ensure the first input window of a partition does not include the previous partition.

| Partition | Label dates | Sample day \(t\) (input end) | Sample days |
|---|---|---|---:|
| Train | 1998-01-08 → 2017-12-31 | 1998-01-07 → 2017-12-30 | 7,298 |
| Purge | 2018-01-01 → 2018-01-07 | — | 0 |
| Validation | 2018-01-08 → 2021-12-31 | 2018-01-07 → 2021-12-30 | 1,454 |
| Purge | 2022-01-01 → 2022-01-07 | — | 0 |
| Test | 2022-01-08 → 2025-09-30 | 2022-01-07 → 2025-09-29 | 1,362 |

Total sample days: 10,114. Total potential target-cell samples: 1,598,012 before eligibility and missing-data exclusions.

Leakage rules:

- A training input window must not contain any validation or test date.
- A validation input window must not contain any test date.
- No sample day is shared between partitions.
- `max(train label dates) < min(validation label dates)`.
- `max(validation label dates) < min(test label dates)`.
- No label date is shared between train, validation and test.
- Thresholds and scalers are fitted on training dates only.

### 7.2 Spatial block validation

Primary evaluation is chronological. Spatial block validation is a secondary diagnostic for spatial generalisation:

- Divide the 158 target cells into **4 contiguous latitude bands** as the default; 5 bands are a sensitivity.
- Merge blocks with fewer than 20 positives in the training period.
- Use leave-one-block-out within training years only; never use test years for block selection.
- Apply a **3-cell buffer** around the held-out block because a 7 × 7 patch extends three cells. Exclude buffer cells from training when validating that block.
- Report mean ± standard deviation across blocks.

Geometry-only viability check (no labels, no positives):

| Blocks | Holdout cells per block | Training cells after 3-cell buffer |
|---:|---:|---:|
| 4 | 39–40 | 63–89 |
| 5 | 31–32 | 64–95 |

These counts show the buffer is geometrically feasible, but they are **before** threshold/observation eligibility exclusions and **positive counts are unknown** until labels exist. Final folds will be smaller. A fold with fewer than 20 training positives must be merged or reported as unstable. The spatial validation is secondary and does not replace the chronological split.

Overlapping patches mean that adjacent target cells share most of their input. Random cell splits would leak; contiguous blocks plus the 3-cell buffer are mandatory for spatial diagnostics.

### 7.3 No random splitting

Random day splits and random cell splits are prohibited as primary evaluation. They are not used for hyperparameter selection or reported test metrics.

---

## 8. Dataset schema

### 8.1 Intermediate per-year files

Directory: `data/interim/imerg_v07_manabi/`

Example: `1998.npz` … `2025.npz`

| Array | Shape | Dtype | Meaning |
|---|---|---|---|
| `precip` | `(days_in_year, 29, 21)` | float32 | mm/day; fill preserved as `-9999.9` |
| `count` | `(days_in_year, 29, 21)` | int8 | `precipitation_cnt` |
| `dates` | `(days_in_year,)` | `<U10` | `YYYY-MM-DD` |
| `lat` | `(29,)` | float64 | Descending |
| `lon` | `(21,)` | float64 | Ascending |
| `polygon_target_mask` | `(29, 21)` | bool | 158 centre-in-polygon targets |
| `land_mask` | `(29, 21)` | bool | Verified land cells; source recorded |
| `context_mask` | `(days_in_year, 29, 21)` | bool | Daily land/valid observation mask for context |
| `polygon_target_count` | scalar | int16 | `158` |
| `target_land_conflicts` | `(n,)` | int16 | Polygon targets failing `land_mask` |
| `land_mask_source` | scalar | `<U64` | Source/version string |

`eligible_target_mask` and `eligible_target_count` are added after `q95_all` is computed; they are not present in the per-year download files. Raw download checkpoints may omit the static masks; the finalized per-year file is written after the mask and QC stages.

### 8.2 Combined time series

File: `data/processed/imerg_v07_manabi_timeseries.npz`

| Array | Shape | Dtype |
|---|---|---|
| `precip` | `(10135, 29, 21)` | float32 |
| `count` | `(10135, 29, 21)` | int8 |
| `dates` | `(10135,)` | `<U10` |
| `lat` | `(29,)` | float64 |
| `lon` | `(21,)` | float64 |
| `polygon_target_mask` | `(29, 21)` | bool |
| `land_mask` | `(29, 21)` | bool |
| `eligible_target_mask` | `(29, 21)` | bool |
| `context_mask` | `(10135, 29, 21)` | bool |
| `cell_ids` | `(158,)` | int16 |
| `cell_lat_idx` | `(158,)` | int16 |
| `cell_lon_idx` | `(158,)` | int16 |
| `cell_global_lat_idx` | `(158,)` | int16 |
| `cell_global_lon_idx` | `(158,)` | int16 |
| `cell_dap4_lat_idx` | `(158,)` | int16 |
| `polygon_target_count` | scalar | int16 |
| `eligible_target_count` | scalar | int16 |
| `target_land_conflicts` | `(n,)` | int16 |
| `land_mask_source` | scalar | `<U64` |

`cell_lat_idx` and `cell_lon_idx` are **local** indices in the 29 × 21 crop (expected local ranges: lat `3..25`, lon `3..17`). `cell_global_lat_idx` and `cell_global_lon_idx` are global IMERG indices in the **descending storage** array (expected ranges: lat `896..918`, lon `991..1005`). `cell_dap4_lat_idx` is the corresponding **original ascending DAP4** latitude index (expected range: `881..903`). Store crop origin scalars `crop_global_lat_start=893` (descending storage), `crop_dap4_lat_start=878` (original DAP4), `crop_global_lon_start=988`, `crop_global_lat_end=921` and `crop_dap4_lat_end=906`.

### 8.3 Thresholds

File: `data/processed/imerg_v07_manabi_thresholds.npz`

| Array | Shape | Dtype |
|---|---|---|
| `q95_all` | `(158,)` | float32 |
| `q90` | `(158,)` | float32 |
| `q99` | `(158,)` | float32 |
| `q95_wet` | `(158,)` | float32 |
| `valid_days` | `(158,)` | int32 |
| `wet_days` | `(158,)` | int32 |
| `q95_ci_low` | `(158,)` | float32 |
| `q95_ci_high` | `(158,)` | float32 |
| `eligible` | `(158,)` | bool |
| `exclusion_reason` | `(158,)` | `<U32` |
| `eligible_target_count` | scalar | int16 |
| `cell_ids` | `(158,)` | int16 |

### 8.4 Labels

File: `data/processed/imerg_v07_manabi_labels.npz`

| Array | Shape | Dtype | Meaning |
|---|---|---|---|
| `labels` | `(10114, 158)` | int8 | 1 positive, 0 negative, **-1 invalid** |
| `valid` | `(10114, 158)` | bool | Target label is usable |
| `sample_dates` | `(10114,)` | `<U10` | Label date \(t+1\) |
| `input_start_dates` | `(10114,)` | `<U10` | \(t-6\) |
| `input_end_dates` | `(10114,)` | `<U10` | \(t\) |
| `cell_ids` | `(158,)` | int16 | Stable cell index |
| `split` | `(10114,)` | int8 | 0=train, 1=validation, 2=test |

`valid` is the unified rule in §6.5: target eligible, target-date observation valid, and all seven target input days valid. `labels == -1` iff `valid == False`. Never read `labels` without `valid`; never treat -1 as a negative class.

### 8.5 Dataset card and checksums

File: `data/processed/imerg_v07_manabi_dataset_card.json`

Contents:

- Product, version, collection concept ID, DOI, citation.
- CMR query date and granule count.
- Date range, missing dates, duplicate dates.
- Grid shape, coordinates, crop indices, target count, land-mask source/version/licence/checksum.
- Threshold criteria and frozen checksum.
- Split definitions and counts.
- Per-year file SHA-256 checksums.
- Known caveats and version-gate result.

---

## 9. Storage and compute estimates

### 9.1 Gridded arrays

| Item | Size |
|---|---:|
| `precip (10135,29,21) float32` | 23.55 MiB |
| `count (10135,29,21) int8` | 5.89 MiB |
| `precipitation_cnt_cond` (optional) | 5.89 MiB |
| `context_mask (10135,29,21) bool` | 5.89 MiB |
| `labels (10114,158) int8` | 1.52 MiB |
| `valid (10114,158) bool` | 1.52 MiB |
| Masks, coordinates, dates, metadata | < 0.2 MiB |

The gridded dataset is small. Store it in compressed NumPy `.npz`; Zarr is unnecessary for this volume.

### 9.2 Per-day subset volume

- One OPeNDAP subset with `precipitation` + `precipitation_cnt` for 29 × 21 cells: approximately **38 KB** (scaled from the 26,622-byte 25 × 17 test).
- 10,135 days: approximately **390 MB (370 MiB)** raw NetCDF, before compression.
- Per-year `.npz` checkpoints are the recommended checkpoint unit.

### 9.3 Patch volume

If every 7-day patch were materialised:

- 1-channel: 1,598,012 × 7 × 1 × 7 × 7 × 4 bytes = **2.04 GiB**.
- 2-channel: **4.08 GiB**.
- MLP: 1,598,012 × 7 × 4 bytes = **42.7 MiB**.

Do not materialise patches. Generate them lazily from the 29 × 21 time series. A batch of 256 two-channel patches is ~0.67 MiB.

### 9.4 Download volume avoided

A full global V07 archive is ~10,135 × ~28 MB ≈ **280 GB**. The OPeNDAP bbox path reduces this to ~390 MB raw, a factor of ~700. The pipeline must not download global granules for the full record.

---

## 10. PyTorch-compatible interface

The implementation will expose two `torch.utils.data.Dataset` classes. Training code is out of scope.

### 10.1 `ManabiMLPDataset`

Returns:

```python
{
    "x": torch.float32,        # (7,)
    "y": torch.float32,        # scalar 0/1
    "valid": torch.bool,       # scalar
    "cell_id": torch.int64,
    "date": str,
}
```

Only valid samples are indexed for training; invalid samples remain available for coverage reporting. Scaler is fitted on training valid target-cell values only.

### 10.2 `ManabiPatchDataset`

Returns:

```python
{
    "x": torch.float32,        # (7, 2, 7, 7): precipitation + context mask
    "y": torch.float32,        # scalar 0/1
    "valid": torch.bool,
    "cell_id": torch.int64,
    "date": str,
}
```

Implementation notes:

- Precompute an index table of `(sample_day, cell_id)` for valid samples.
- Extract the 7 × 7 patch from the in-memory `(T,29,21)` arrays.
- No padding is expected; abort if a target patch would leave the crop.
- Apply the training-fitted `log1p` + z-score transform to the precipitation channel only.
- Set missing entries to 0 **after** transformation; set the context mask to 0.
- The mask channel is never transformed.
- Use `num_workers > 0` if I/O or transform cost warrants it; the arrays are small enough for in-memory workers.

### 10.3 Scaler scope

- **MLP scaler:** fit on all valid target-cell training values (158 cells × training days, excluding missing/ineligible).
- **Spatial scaler:** fit on all valid **land context cells** in the 29 × 21 crop over training dates, including target and non-target land cells.
- Exclude ocean, outside-crop, missing, and validation/test values.
- Save both scalers separately; do not reuse the MLP scaler for patches or vice versa without documenting the distribution mismatch.
- The mask channel is never normalised.

### 10.4 Batch shapes

| Model | Batch shape |
|---|---|
| MLP | `(B, 7)` |
| CNN 2D | `(B, 14, 7, 7)` after time-and-channel reshape |
| CNN-LSTM | `(B, 7, 2, 7, 7)` → `(B, 7, F)` internally |
| ConvLSTM | `(B, 7, 2, 7, 7)` |

The mask channel is included for CNN 2D, CNN-LSTM and ConvLSTM. The MLP uses valid-only samples and no mask.

---

## 11. Quality checks

Detailed automation is specified in `docs/data_pipeline.md`. The dataset design requires:

- exactly 10,135 unique dates in the product range;
- no duplicate dates;
- no negative, fill-derived or infinite precipitation in valid data;
- `precipitation_cnt` is `int8`, unmasked and in 0–48;
- `lat`, `lon` and `time` are explicitly retrieved and validated, not inferred from data shapes;
- `_FillValue` sentinels are preserved and not dropped by `np.asarray()`;
- consistent 29 × 21 grid, coordinates and `mm/day` units on every day;
- `polygon_target_mask.sum() == 158` and `polygon_target_count == 158`;
- `eligible_target_mask` is a subset of `polygon_target_mask & land_mask`; `eligible_target_count <= 158` and is reported;
- a verified `land_mask` with recorded source, version, licence and checksum;
- any `target_land_conflicts` are recorded, reported and investigated; the 158-cell polygon record is preserved;
- `context_mask` matches the daily validity rule and is not used to invalidate target samples;
- label prevalence and class balance reported per split/cell/year;
- threshold stability diagnostics and frozen-threshold checksum;
- zero train/validation/test date overlap and no input-window crossing;
- explicit label-date separation: `max(train label) < min(validation label)` and `max(validation label) < min(test label)`;
- spatial block buffer checks;
- `labels == -1` exactly where `valid == False`.

---

## 12. Remaining uncertainties

1. **Land-mask source.** No authoritative land mask exists in the repository. The CHIRPS proxy gives 90/158 full 7 × 7 land context, but it is not final. Patch generation is blocked until an approved land mask is selected.
2. **V08 release timing.** V08 Final is not available as of 2026-11-30. The version gate must be re-run at pipeline start.
3. **OPeNDAP index-space correction.** The earlier DAP4 request used `lat 880..904`, which were the correct **original ascending** indices for the old 25 × 17 crop. The design error was treating descending storage indices `893..921` as DAP4 indices. The new single-date request must use original DAP4 `lat 878..906`, `lon 988..1008`, then transpose and flip latitude for storage. These indices remain hypotheses until the DAP4 test passes.
4. **DAP4 coordinates.** The data CE does not explicitly request `lat`, `lon` or `time`. A separate coordinate CE is documented; the response must be checked for coordinate presence, shapes, values and date consistency. Do not infer coordinates from array shape.
6. **OPeNDAP throughput.** The 3-date smoke test is not a throughput test. Run a 100-date test before the full download.
7. **Quality criterion.** `count > 0` is the recommended primary rule; `count >= 12` and `count >= 24` require a data audit before adoption.
8. **Bootstrap.** Moving block bootstrap uses 7-day blocks on the daily calendar; 14/30-day blocks are sensitivity. Missing dates are retained and circular edges are used; block length uncertainty remains.
9. **Spatial positives.** Geometry-only block counts are viable, but positive counts per fold are unknown until labels exist.
10. **Early record.** 1998–2000 relies on older input streams and has different sampling characteristics; do not overinterpret multi-year trends.
11. **No gauge validation.** Labels are satellite-retrieval-based; no INAMHI gauge validation is included.
12. **CHIRPS comparison.** CHIRPS `rnl` is a separate comparison dataset, not a training input and not mixed with IMERG.
13. **Boundary/licence.** The official polygon and IMERG are attributed; redistribution terms should be re-checked before publishing derived data.

---

## 13. Readiness and decision

The design is corrected but **not ready for patch generation** until a verified land mask is selected. The source, corrected crop, tensors, labels, splits, storage and QC are specified; the DAP4 endpoint mechanics are verified, but the location-correct request and explicit coordinate retrieval are pending.

**Recommendation: CONDITIONAL GO.**

Conditions:

1. Owner approves the separate `polygon_target_mask`/`land_mask`/`eligible_target_mask` design, the 29 × 21 crop, the 2-channel input and the `q95_all` exclusion rule.
2. A verified land-mask source is selected and documented.
3. The V08 version gate is re-run at pipeline start; V08 must not be mixed with V07.
4. A location-correct single-date DAP4 test passes with explicit `lat`/`lon`/`time` retrieval and preserved fill values, followed by the 100-date throughput test.
5. The wet-day guard, minimum-observation rules, daily-calendar moving block bootstrap, `labels=-1` invalid encoding and input-window/label-date leakage assertions are implemented.
6. The pipeline is not started until the project owner explicitly approves execution.

No blocking technical issue was found, but the land-mask source and the corrected location test are hard prerequisites.

---

## Appendix A — References

- NASA GPM IMERG V07 daily catalog:  
  <https://www.earthdata.nasa.gov/data/catalog/ges-disc-gpm-3imergdf-07>
- NASA GPM IMERG V08 transition schedule:  
  <https://gpm.nasa.gov/data/news/imerg-v08-transition-schedule>
- NASA GPM V08 schedule update (2026-08-06):  
  <https://gpm.nasa.gov/data/news/update-imerg-v08-transition-schedule-aug-2026>
- NASA Earthdata V08 transition alert:  
  <https://www.earthdata.nasa.gov/data/alerts-outages/transition-gpm-imerg-products-v08>
- CMR collections API:  
  <https://cmr.earthdata.nasa.gov/search/collections.json?short_name=GPM_3IMERGDF>
- IMERG V07 DOI: `10.5067/GPM/IMERGDF/DAY/07`
- Natural Earth land: <https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-land/>
- GSHHG: <https://www.soest.hawaii.edu/pwessel/gshhg/>
- ESA WorldCover: <https://worldcover2021.esa.int/>

## Appendix B — Existing evidence

- `reports/satellite_data_feasibility.md`
- `reports/imerg_experiment.json`
- `reports/chirps_experiment.json`
- `reports/manabi_boundary_summary.json`
- `data/processed/imerg_manabi_sample.npz` (25 × 17 audit sample; do not overwrite)
- `data/processed/chirps_manabi_sample.npz` (audit sample; do not overwrite)
- `data/raw/manabi_boundary.geojson`

The existing three-day sample files are audit evidence. They are not overwritten by this design.
