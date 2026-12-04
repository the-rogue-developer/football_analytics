# Cropped ball retry comparison

The replay uses both SNGS-090 misses from Task 23 and the SNGS-021 pass from the
follow-up diagnostic. It compares the opt-in retry with the existing pipeline
using the same frame schedules, YOLO11s full-frame caches, player tracks,
homographies, and combined manual ground-contact inputs from the prior
diagnostic. Possession and pass thresholds are fixed. The disabled ball CSV
hashes matched the prior diagnostic exactly. [Frozen labels and height inputs](../diagnostic/README.md)

## Results

| Run | Visible labels | Matched observations, off → on | New false associations | Extra calls | Crop observations accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| SNGS-090, 310 frames | 64 | 42 → 44 | 0 | 85 | 14 |
| SNGS-021, 125 frames | 67 | 56 → 57 | 0 | 17 | 2 |
| Total | 131 | 98 → 101 | 0 | 102 | 16 |

A match requires an observed box centre within 10 source pixels of a reviewed
visible ball. Interpolations are not observations. A false association is an
observed box outside that tolerance on a visible frame, or any observation on
a verified occluded frame. Seven occluded labels are also scored for false
associations. Two uncertain labels are excluded. The same one false
association occurred in both variants, and no previously matched observation
was lost. Only two crop acceptances were directly verified on scored frames.
The other 14 have no scored label. The third recovery came from a subsequent
full-frame association.

| Labelled pass | Release and reception comparison |
| --- | --- |
| SNGS-090 122 → 146 | The release at 122 remained an observed airborne ball. Reception at 146 changed from missing to interpolated. The crop recovered frame 150, and the re-established trajectory accepted the full-frame observation at 152. Confirmed possession was still absent at both ends. |
| SNGS-090 363 → 385 | The release at 363 remained interpolated after a retry. Reception at 385 remained uncertain after the occlusion. There was no confirmed possession near either endpoint. |
| SNGS-021 204 → 243 | The exact release frame remained missing and reception remained interpolated. Crop recovery at 196 allowed control to confirm at 198–199. The estimated release moved from 192 to 199, within the ±6-frame tolerance. The candidate 199 → 241 still had only 35/43 observed samples and was unresolved. |

Confirmed possession increased from 1 to 3 scheduled frames in SNGS-090 and
from 7 to 9 in SNGS-021. Both variants scored 0 true positives, 0 false
positives, and 3 missed passes. Precision is undefined and recall is 0/3.
[Per-frame changes and endpoint evidence](report.json)

**Decision.** Keep the retry opt-in. This replay used 102 extra detector calls
over 435 scheduled frames to recover three reviewed observations, with no
accepted pass. The release-timing improvement on SNGS-021 is useful evidence
for further evaluation. Scored labels cover only a subset of accepted crops,
so the measured false-association count applies to that subset.

## Rerun

Run the prior pass diagnostic first if its saved runs or combined height JSON
files are missing. The comparison reuses the existing full-frame caches and
checks that the disabled run reproduces the frozen ball CSV. The separate
analyzer runs and match footage stay local. Omit `--replay` to score existing
paired exports without detector calls. [Prior diagnostic commands](../diagnostic/README.md#rerun)

```powershell
$root = Join-Path $env:USERPROFILE 'Documents/ChatGPT/football project'
$runs = Join-Path $root 'benchmark-runs'
$out = Join-Path $runs 'ball-crop-retry'
$env:YOLO_CONFIG_DIR = Join-Path $root 'benchmark-runtime/ultralytics-config'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& '.venv/Scripts/python.exe' benchmarks/passes/crop-retry/evaluate.py "$runs" "$out/report.json" --replay
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& '.venv/Scripts/python.exe' benchmarks/passes/crop-retry/evaluate.py "$runs" "$out/recheck.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ((Get-FileHash "$out/report.json").Hash -ne (Get-FileHash "$out/recheck.json").Hash) { throw 'Comparison changed on repeat' }
```
