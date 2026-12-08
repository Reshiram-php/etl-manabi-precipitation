# Task 10E - Diseno y auditoria de evaluacion espacial

- Proyecto: `D:\manabi-flood-prediction`
- Fecha UTC de finalizacion: `2026-12-06T02:16:53.383694+00:00`
- Alcance: bloques latitudinales, buffer, leakage, protocolos, compatibilidad de arquitecturas, pruebas y evidencia.
- Sin entrenamiento, sin descargas, sin creacion de datasets, sin cambios de particiones/etiquetas/umbrales y sin modificar artefactos previos.
- Veredicto de ejecucion: **BLOCKED_PENDING_APPROVAL**
- Auditoria de diseno: **PASS**

## Resumen ejecutivo

- El universo nominal tiene 158 celdas; 157 son elegibles y `T13C08` queda excluida con `labels_all=-1` (`not_in_geographic_target_mask`).
- No existe un artefacto previo con la asignacion espacial aprobada. Se genero un candidato determinista de bandas latitudinales contiguas minimax, pero no se guardo como dataset ni se uso para entrenamiento.
- El esquema candidato de 4 bloques produce 44/38/39/36 celdas elegibles; el de 5 bloques, 34/30/27/30/36.
- La tabla documental de 39-40 celdas por bloque (4 bloques) y 31-32 (5 bloques) no se reproduce con las 157 celdas elegibles actuales.
- El buffer aprobado de 3 celdas no elimina el solapamiento directo de parches 7x7. Se necesita un buffer de 6 celdas para separacion Chebyshev >=7.
- Se recomienda protocolo C (combinado espacio-tiempo) como primario, protocolo A solo como diagnostico espacial secundario tras autorizar un split temporal interno, y protocolo B no recomendado.
- Los escaladores globales de Task 10D incluyen todos los bloques; cualquier evaluacion espacial estricta requiere reajuste por fold. No se reajusto nada en Task 10E.
- No se entreno ni se creo ningun dataset. El estado queda bloqueado hasta aprobar D1-D4.

## Entradas verificadas

| Rol | Ruta | SHA-256 | Bytes | Verificado |
|---|---|---|---:|---|
| imerg_v07_timeseries | `data/processed/imerg_v07_manabi_timeseries.npz` | `157a004b076ef40714e4e5d64f51f108e5f61fb30e32fa9a6da6a1b959cfe017` | 10261639 | True |
| imerg_v07_labels | `data/processed/imerg_v07_manabi_labels.npz` | `fa38dc43655e3e2204d7ac10f1152c68070a62e7a6eb7dd1c4474dd9cae5cdc8` | 110255 | True |
| imerg_v07_thresholds | `data/processed/imerg_v07_manabi_thresholds.npz` | `960f02baaeaf7e27a41c5d12ce4ddbb9f44357695dc18f9717d9303b1aa1014e` | 13810 | True |
| task_10c_sample_index | `data/processed/task_10c/sample_index.npz` | `e9a629b377b7f60dd71025d1bdeae75612bd61c2cc88d829abaf398f97191da0` | 1892283 | True |
| land_mask | `data/processed/geographic_masks/land_mask.npz` | `9a651e9817aa16425dfbaefde007fd8120972dbcedde308ce453ba1f213d1899` | 1790 | True |
| geographic_target_mask | `data/processed/geographic_masks/geographic_target_mask.npz` | `e3effb88bed57e0d6f215b824db289cb9556f8a625ffa27f0e876f60e0b7329c` | 2564 | True |
| target_cell_inventory | `data/processed/target_domain/target_cell_inventory.csv` | `63c059c2e6ab95610773ba103945df189bcd65bcb544f1986a060e082325b81d` | 10740 | True |
| task_10b_cell_id_map | `reports/task_10b/cell_id_map.csv` | `e11ebb8ae7da66a89688e4fa7b6720117cf3404a2ec34ae15f72c4aca37057d7` | 10854 | True |
| task_10b_excluded_cells | `reports/task_10b/excluded_cells.csv` | `d047663f5f6338b02bc719863dae5ab39d34267ecada727ecf8eeec19772d657` | 211 | True |
| mlp_inputs_raw | `data/processed/task_10c/mlp_inputs_raw.npz` | `51f53e3201fbc0211ae39b763069373575d7ae6e5228e92701715f8e2a65a7f6` | 7811258 | True |
| dataset_design | `docs/dataset_design.md` | `78b63af7cc5522e620c128cac4f68170c5ce2c5c51d41da943aa2990df2bb82b` | 45513 | True |
| data_pipeline | `docs/data_pipeline.md` | `8034977d082c802d3ea619599c80e37172c57819eb60de9cef0e892e05cc12f9` | 36158 | True |
| patch_extractor | `reports/task_10c/scripts/patch_extractor.py` | `a7cdca2e2bd2229082a2ec34fa775f550e6d64aac7bd867e58ee5f3e3fa4e5ed` | 5491 | True |
| task_10d_spatial_dataset | `reports/task_10d/scripts/spatial_dataset.py` | `a66419047c74251a36ee0cd4fa473804791760c448d7eebeafe71e22deb76006` | 7380 | True |
| task_10d_spatial_scaler | `data/processed/task_10d/spatial/spatial_scaler.json` | `1a533a97e1b13ebfeeca49d78efce51bc3c25ca45addad3571cc5e9a8135791e` | 421 | True |
| task_10b_checksums | `reports/task_10b/checksums.sha256` | `69911cd2e2ceda03428b66cd185a5001b9513e7ac9e0484d36818456f2bb570a` | 3512 | True |
| task_10c_checksums | `reports/task_10c/checksums.sha256` | `2250846097a692c5a80fbb715a4f2ee6ec90da3640c2c29855300d87fe3671b9` | 1838 | True |
| task_10d_checksums | `reports/task_10d/checksums.sha256` | `e4b569c5b2a845f53decb61e39727e2caa013760e1db0abc7a2a572a619156f1` | 2886 | True |

- Se verificaron los manifiestos `reports/task_10b/checksums.sha256`, `reports/task_10c/checksums.sha256` y `reports/task_10d/checksums.sha256` antes y despues de la auditoria.
- Los hashes de entrada y los artefactos previos no cambiaron.

## Universo objetivo y exclusion

- Celdas objetivo nominales: 158.
- Celdas elegibles: 157.
- Celda excluida: `T13C08` / `G13C08` (fila 13, columna 8).
- Razon: `not_in_geographic_target_mask`; `labels_all=-1`.
- La celda excluida no se trato como negativa ni se incluyo en ningun bloque.

## Bloques candidatos

| Esquema | Bloque | Filas | Latitud max | Latitud min | Celdas elegibles | Celdas nominales |
|---|---|---|---:|---:|---:|---:|
| 4_blocks | B1 | 3-10 | 0.3500000000 | -0.3500000000 | 44 | 44 |
| 4_blocks | B2 | 11-14 | -0.4500000000 | -0.7500000000 | 38 | 39 |
| 4_blocks | B3 | 15-18 | -0.8500000000 | -1.1500000000 | 39 | 39 |
| 4_blocks | B4 | 19-25 | -1.2500000000 | -1.8500000000 | 36 | 36 |
| 5_blocks | B1 | 3-9 | 0.3500000000 | -0.2500000000 | 34 | 34 |
| 5_blocks | B2 | 10-12 | -0.3500000000 | -0.5500000000 | 30 | 30 |
| 5_blocks | B3 | 13-15 | -0.6500000000 | -0.8500000000 | 27 | 28 |
| 5_blocks | B4 | 16-18 | -0.9500000000 | -1.1500000000 | 30 | 30 |
| 5_blocks | B5 | 19-25 | -1.2500000000 | -1.8500000000 | 36 | 36 |

![Bloques 4](spatial_blocks_4.svg)

![Bloques 5](spatial_blocks_5.svg)

La asignacion es un candidato de trabajo, no un artefacto aprobado. No se creo `imerg_v07_manabi_spatial_blocks.npz` ni ningun dataset derivado.

## Inconsistencia documental

| Esquema | Holdout documentado | Holdout candidato | Entrenamiento documentado tras buffer 3 | Entrenamiento candidato tras buffer 3 |
|---|---:|---:|---:|---:|
| 4_blocks | 39-40 | 44/38/39/36 | 63-89 | 84/63/71/91 |
| 5_blocks | 31-32 | 34/30/27/30/36 | 64-95 | 93/78/72/80/91 |

- El desacuerdo no se resolvio cambiando la documentacion ni recalculando etiquetas/umbrales.
- La documentacion fue escrita antes de la elegibilidad final; las tablas son geometria-only. Aun con 158 celdas nominales no se reproducen los rangos documentados de holdout.

## Geometria de buffer y leakage

- Parche: 7x7 (radio 3).
- Solapamiento directo: `max(abs(delta_row), abs(delta_col)) <= 6`; separacion minima sin solapamiento: 7 celdas.
- Buffer aprobado: 3 celdas; suficiente para evitar solapamiento directo: `False`.
- Buffer estricto recomendado: 6 celdas.
- La autocorrelacion espacial y la dependencia meteorologica no se eliminan con ningun buffer geometrico; las metricas deben reportarse por bloque.

### Zona de solapamiento con buffer de 3 celdas (4 bloques)

| Fold | Celdas en zona 4-6 | Muestras train | Positivos train | Negativos train |
|---|---:|---:|---:|---:|
| B1 | 28 | 204344 | 10219 | 194125 |
| B2 | 37 | 270026 | 13504 | 256522 |
| B3 | 45 | 328410 | 16425 | 311985 |
| B4 | 27 | 197046 | 9854 | 187192 |

### Estadisticas de fold con buffer (4 bloques)

| Buffer | Fold | Holdout celdas | Buffer celdas | Train celdas | Train muestras | Train positivos | Distancia minima | Solapamiento directo | Pares |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| 3 | B1 | 44 | 29 | 84 | 613032 | 30659 | 4 | True | 445 |
| 6 | B1 | 44 | 57 | 56 | 408688 | 20440 | 7 | False | 0 |
| 3 | B2 | 38 | 56 | 63 | 459774 | 22994 | 4 | True | 595 |
| 6 | B2 | 38 | 93 | 26 | 189748 | 9490 | 7 | False | 0 |
| 3 | B3 | 39 | 47 | 71 | 518158 | 25914 | 4 | True | 781 |
| 6 | B3 | 39 | 92 | 26 | 189748 | 9489 | 7 | False | 0 |
| 3 | B4 | 36 | 30 | 91 | 664118 | 33213 | 4 | True | 292 |
| 6 | B4 | 36 | 57 | 64 | 467072 | 23359 | 7 | False | 0 |

### Esquema de 5 bloques

| Buffer | Fold | Train celdas | Train muestras | Train positivos | Distancia minima | Solapamiento directo | Pares |
|---:|---|---:|---:|---:|---:|---|---:|
| 3 | B1 | 93 | 678714 | 33943 | 4 | True | 397 |
| 6 | B1 | 66 | 481668 | 24089 | 7 | False | 0 |
| 3 | B2 | 78 | 569244 | 28469 | 4 | True | 669 |
| 6 | B2 | 37 | 270026 | 13505 | 7 | False | 0 |
| 3 | B3 | 72 | 525456 | 26279 | 4 | True | 705 |
| 6 | B3 | 28 | 204344 | 10220 | 7 | False | 0 |
| 3 | B4 | 80 | 583840 | 29199 | 4 | True | 730 |
| 6 | B4 | 36 | 262728 | 13139 | 7 | False | 0 |
| 3 | B5 | 91 | 664118 | 33213 | 4 | True | 292 |
| 6 | B5 | 64 | 467072 | 23359 | 7 | False | 0 |

- Regla de merge (<20 positivos train): violaciones = 0; no se requiere merge con el candidato.
- Con buffer de 6 celdas, los folds interiores de 4 bloques quedan con 26 celdas de entrenamiento, pero mantienen >=9,489 positivos.

## Comparacion de protocolos

| Protocolo | Train | Validation | Test | Aislamiento temporal | Estado |
|---|---|---|---|---|---|
| A | Otros bloques, anos train | No autorizado | Bloque retenido, anos train | Parcial | Secundario condicionado |
| B | Otros bloques, todos los anos | Ninguno | Bloque retenido, todos los anos | No | No recomendado |
| C | Otros bloques, anos train | Otros bloques, anos validation | Bloque retenido, anos test | Si | Primario recomendado |

![Protocolos](protocol_comparison.svg)

### Conteos del protocolo C (4 bloques)

| Buffer | Fold | Train muestras | Train pos | Validation muestras | Validation pos | Test muestras | Test pos |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | B1 | 613032 | 30659 | 122136 | 4366 | 59928 | 2840 |
| 3 | B2 | 459774 | 22994 | 91602 | 3396 | 51756 | 2417 |
| 3 | B3 | 518158 | 25914 | 103234 | 3995 | 53118 | 2616 |
| 3 | B4 | 664118 | 33213 | 132314 | 5116 | 49032 | 2614 |
| 6 | B1 | 408688 | 20440 | 81424 | 2881 | 59928 | 2840 |
| 6 | B2 | 189748 | 9490 | 37804 | 1413 | 51756 | 2417 |
| 6 | B3 | 189748 | 9489 | 37804 | 1546 | 53118 | 2616 |
| 6 | B4 | 467072 | 23359 | 93056 | 3645 | 49032 | 2614 |

- Protocolo recomendado: **C**; buffer recomendado: **6** celdas; bloques recomendados: **4**.
- Advertencia: Protocol C measures combined space-time generalization, not exclusively spatial generalization.
- Protocolo A requiere un split temporal interno dentro de los anos de entrenamiento; no existe en las particiones aprobadas y no se creo.
- Etiquetas de test nunca se usaron para umbrales, escaladores o seleccion de bloques.

## Compatibilidad de arquitecturas

| Elemento | Resultado |
|---|---|
| Estado | PASS |
| Mismas celdas/etiquetas | True |
| Acceso lazy preservado | True |
| Parches materializados | False |
| MLP | X=(4, 7), y=(4,) |
| CNN | patch=(4, 7, 2, 7, 7), reshaped=(4, 14, 7, 7) |
| CNN-LSTM | (4, 7, 2, 7, 7) |
| ConvLSTM | (4, 7, 2, 7, 7) |

- La auditoria solo verifico formas y acceso lazy con una muestra de test por bloque; no entreno ni creo un dataset de parches.

## Integridad temporal

| Split | Muestras | Fecha minima | Fecha maxima | Fechas unicas |
|---|---:|---|---|---:|
| train | 1145786 | 1998-01-08 | 2017-12-31 | 7298 |
| validation | 228278 | 2018-01-08 | 2021-12-31 | 1454 |
| test | 213834 | 2022-01-08 | 2025-09-30 | 1362 |

- Purga 2018 presente en particiones: `False`.
- Purga 2022 presente en particiones: `False`.
- `train < validation < test`: `True` / `True`.
- Conteos de split sin cambios: `True`.

## Decisiones requeridas

- **D1** (PENDING_APPROVAL): No approved spatial block assignment artifact or exact latitude boundaries exist.
  Recomendacion: Approve the deterministic minimax contiguous-row algorithm and candidate boundaries in block_boundaries.json.
- **D2** (PENDING_APPROVAL): The approved 3-cell buffer does not eliminate direct patch overlap: training cells at Chebyshev distance 4-6 still share at least one input pixel with holdout patches.
  Recomendacion: Retain 3-cell as a documented sensitivity, but use a 6-cell exclusion buffer for strict no-direct-overlap primary spatial inference.
- **D3** (PENDING_APPROVAL): Protocol A requires an inner temporal validation split within training years that is not part of the approved partitions.
  Recomendacion: Use protocol C as the primary combined space-time protocol; keep A as a secondary pure-spatial diagnostic only after the inner split is authorized.
- **D4** (PENDING_APPROVAL): The existing Task 10D global scalers include all spatial blocks and are not fold-specific.
  Recomendacion: In a future authorized implementation, refit MLP and spatial scalers per spatial fold using only training cells/dates outside the holdout block and buffer.

Configuracion recomendada si se aprueba:

- `blocks`: `4`
- `sensitivity_blocks`: `5`
- `block_assignment`: `minimax contiguous latitude rows over 157 eligible cells`
- `primary_protocol`: `C`
- `secondary_protocol`: `A`
- `strict_buffer_width_cells`: `6`
- `approved_buffer_width_cells`: `3`
- `fold_specific_scalers_required`: `True`
- `threshold_selection`: `validation only; test labels never used`

## Validacion y evidencia

- Tests automatizados: **24/24 PASS** (failures=0, errors=0, skipped=0).
- Auditoria de diseno: **PASS**; estado de Task 10E: **BLOCKED_PENDING_APPROVAL**.
- No se entreno ningun modelo, no se descargo nada, no se creo dataset Task 10E y no se modifico ningun artefacto previo.
- Se verificaron hashes de entradas y manifiestos Task 10B/10C/10D antes y despues.

Tests:

- `__main__.Task10ETests.test_01_core_input_hashes_unchanged`: PASS
- `__main__.Task10ETests.test_02_prior_checksum_manifests_unchanged`: PASS
- `__main__.Task10ETests.test_03_target_counts_and_excluded_cell`: PASS
- `__main__.Task10ETests.test_04_candidate_block_boundaries_are_exact`: PASS
- `__main__.Task10ETests.test_05_block_assignments_are_complete_and_disjoint`: PASS
- `__main__.Task10ETests.test_06_eligible_cell_table_contains_both_schemes`: PASS
- `__main__.Task10ETests.test_07_geometry_counts_match_assignment`: PASS
- `__main__.Task10ETests.test_08_split_counts_and_temporal_order`: PASS
- `__main__.Task10ETests.test_09_block_distribution_totals_match_split_totals`: PASS
- `__main__.Task10ETests.test_10_block_distribution_exact_4_block_counts`: PASS
- `__main__.Task10ETests.test_11_buffer_geometry_contract`: PASS
- `__main__.Task10ETests.test_12_three_cell_buffer_is_insufficient_exact`: PASS
- `__main__.Task10ETests.test_13_six_cell_buffer_has_no_direct_patch_overlap`: PASS
- `__main__.Task10ETests.test_14_overlap_zone_counts_recomputed_exact`: PASS
- `__main__.Task10ETests.test_15_overlap_geometry_recomputed_from_coordinates`: PASS
- `__main__.Task10ETests.test_16_merge_rule_not_triggered`: PASS
- `__main__.Task10ETests.test_17_protocol_c_primary_and_temporally_isolated`: PASS
- `__main__.Task10ETests.test_18_protocol_a_and_b_are_documented_as_blocked_or_rejected`: PASS
- `__main__.Task10ETests.test_19_documentation_conflict_is_recorded`: PASS
- `__main__.Task10ETests.test_20_architecture_compatibility_shapes`: PASS
- `__main__.Task10ETests.test_21_status_is_blocked_pending_approval`: PASS
- `__main__.Task10ETests.test_22_no_training_downloads_or_datasets`: PASS
- `__main__.Task10ETests.test_23_input_and_output_registers_are_complete`: PASS
- `__main__.Task10ETests.test_24_execution_audit_scope_flags`: PASS

## Limites y advertencias

- El candidato de bloques no esta aprobado y no debe usarse para generar folds de entrenamiento hasta resolver D1.
- El buffer de 3 celdas es insuficiente para separacion directa de parches; usar 6 celdas si se requiere evitar solapamiento de pixeles, aceptando la perdida de celdas de entrenamiento.
- Un buffer geometrico no elimina autocorrelacion espacial ni dependencia meteorologica; no se deben reportar muestras como independientes.
- El protocolo C mide generalizacion espacio-temporal combinada, no generalizacion puramente espacial.
- No se creo el split temporal interno que requiere el protocolo A.
- Los escaladores globales de Task 10D no son fold-specific; se requiere reajuste futuro por fold.

## Salidas

| Ruta | Bytes | SHA-256 |
|---|---:|---|
| `reports/task_10e/architecture_compatibility.json` | 902 | `fea593f496f7d3abfab2c098625072859cbef006f0e3975996ebe895fcb46064` |
| `reports/task_10e/audit_summary.json` | 6675 | `804448f302ccff9949a5b0fb161f88ec3f0e3d7fc57d1f18465318911a2281a7` |
| `reports/task_10e/block_boundaries.json` | 5649 | `335e755f6c70054333882aebc169f04339aa5c2a4975c2c7f20c357d8fee9103` |
| `reports/task_10e/block_distribution_by_split.csv` | 1764 | `2b4152bd447e5b70fa5853398265101250c0e29e29d5af3e4b0df04ebf9f24ee` |
| `reports/task_10e/block_geometry_summary.csv` | 712 | `fe44f0708819c93ec01641b41c9ad0b91b546536f69f3698dc7d3a29d61a155f` |
| `reports/task_10e/buffer_analysis.csv` | 2626 | `b36b410433d4120f7e936ae9521f0eaaca53338a4163a6ac13cc80ebaeaad81e` |
| `reports/task_10e/buffer_geometry_audit.json` | 4250 | `2a25e2996731ab4f3183fffc5811d7af8464cb5cc83b236eea1d85e6479223ff` |
| `reports/task_10e/buffer_overlap_zone.csv` | 1429 | `8b47b8f6fcecd1fb165758de7aa0bb79f42afa7c24540040db91a2a7f8a09088` |
| `reports/task_10e/buffer_sensitivity.json` | 31197 | `3db16cb9cceee281027ca8909462b75aed835f75acd7c285a876dbb9a9ef9c76` |
| `reports/task_10e/design_decision_required.json` | 2038 | `c5eb6a4d7e9a9f081fdadebdd14a9620d4e410e393a5cf81893f43352990893f` |
| `reports/task_10e/distribution_audit.json` | 13436 | `c2602cc48b4088b50f35d11a1460c6058833569b51f1a04103a8624f9a1262eb` |
| `reports/task_10e/documentation_consistency.json` | 2418 | `2c9fe07c9dd19b42b6f6221cd7a90f4ac0f99776accaaed6c86cdd266e7e9318` |
| `reports/task_10e/eligible_target_cells.csv` | 11109 | `089e19acb90834df37628bab2f47dfc42bd985ae2820cce62a83a0fe09418960` |
| `reports/task_10e/excluded_target_cells.csv` | 213 | `55bb1ea2de09a62108409ca6552f53029d50436485ee3e946f87cfd1f91e4253` |
| `reports/task_10e/execution_audit.json` | 196 | `b837f861d818e2d5068ba9c7b53616538dbc6d9cdaa7ff15183d92f6a8385009` |
| `reports/task_10e/fold_buffer_summary.csv` | 1420 | `312a422f6d769c042e204235eab6b5c33e0c0610c0e5581649099f23ebde4487` |
| `reports/task_10e/input_register.csv` | 2918 | `384dfcb2ab025be3738c62dbe8a60fa05adf93662a6bbfa96278e9d0acefb6ba` |
| `reports/task_10e/protocol_comparison.csv` | 4311 | `445663ef9576eef4db31f56f1f1989a2f46e862a6e152b127b99fdde5f7f3557` |
| `reports/task_10e/protocol_comparison.json` | 17844 | `a3d31b167546dc4f23666c3b3f14c4c4f3e68385490ce50bf05c7ef498d21160` |
| `reports/task_10e/protocol_comparison.svg` | 3094 | `43876ff90fa3e765f22ea1395b10e46d133e2ea5a029a4625c2e6a42769c217a` |
| `reports/task_10e/risks_and_limitations.md` | 2108 | `202b143e09420ac6ab86af6ada4ccc362d83bfa68b0006e148bbe3e46bcd876f` |
| `reports/task_10e/scripts/build_figures.py` | 6314 | `c70d976d24980fd99a3e1802407f69fce6ab598977e65e0c388d2437706c1670` |
| `reports/task_10e/scripts/finalize_task_10e.py` | 19628 | `639b60437b26245a8d7e21909a08e5a44ac545dbc91bc3229dfb105734a94e58` |
| `reports/task_10e/scripts/package_evidence.py` | 5954 | `289b22dfd8ac72ee9ab8161cb9cde3b89680db0dc78622ce9dcb20798f80cb42` |
| `reports/task_10e/scripts/spatial_design_audit.py` | 47544 | `197b93c0ef23818d06f3c7ba077d29439e6c3cf74099b697aa2038c39870d31b` |
| `reports/task_10e/spatial_blocks_4.csv` | 9195 | `4dbbb2c8c970f01342364754aae8f3d82f976b500e1c5ffefa8dbf73a893b6d1` |
| `reports/task_10e/spatial_blocks_4.svg` | 66310 | `9d580de46347364b17ca328ce846b73cece337213aad8195481dbd8742017c4d` |
| `reports/task_10e/spatial_blocks_5.csv` | 9171 | `89c3a3a33a98c0b6bac8ff840f04e2a3f1fc805fcbc52eacd142e1be027e8c7f` |
| `reports/task_10e/spatial_blocks_5.svg` | 66453 | `b20a690b8e054a902034cc0d8f2ede3d68bbf245078ef3249522bdc46ba0d672` |
| `reports/task_10e/tests/test_spatial_design.py` | 25671 | `ede2ff022471bf86c07b02bcb578db0db8be95630b7052c4e9fcffb19156224e` |

- `reports/task_10e/output_register.csv` no incluye reporte, tests, checksums ni manifiesto de evidencia por diseno.
- Reporte: `reports/task_10e/TASK_10E_REPORT.md`.
- Checksums: `reports/task_10e/checksums.sha256`.
- ZIP de evidencia: `reports/task_10e_spatial_design_evidence.zip` (se crea y verifica despues del reporte).

## Veredicto

**BLOCKED_PENDING_APPROVAL** - La auditoria de diseno paso y no se entreno ni creo ningun dataset, pero la ejecucion de folds espaciales queda bloqueada hasta aprobar: limites/artefacto de bloques, politica de buffer, autorizacion del protocolo A o uso de C, y reajuste de escaladores por fold.
