# Controlled pass endpoint diagnostic

This experiment uses the same two SNGS-090 passes and one SNGS-021 pass as the
cropped retry benchmark. Both automatic variants reproduced the saved benchmark
report byte for byte. The paired intervention starts from the crop-enabled variant.
Its ball positions are automatic and its height inputs are the previously fixed
manual annotations from that benchmark. The diagnostic uses baseline commit
`ffe293f09f7331e3f2c655f62ebf90c6f3e84cb5`. [Automatic baseline](../crop-retry/README.md)

## Controlled intervention

Replace ball positions only on visible reviewed frames within ±0.24 s of a
labelled release or reception. The positions come from the source-verified
centres in the previous diagnostic. The contact review gives approximate
centre-to-turf offsets on frames already verified as grounded. Projection uses
the saved homographies. Airborne and unknown-height positions remain in image
space. Occluded and uncertain frames receive no manual point. The rest of the
travel retains its automatic observations. [Frozen image review](../diagnostic/README.md#review-and-comparison) · [Contact offsets](contact-review.json)

The diagnostic substitutes 45 positions including 14 grounded frames on SNGS-090,
and 25 positions including 25 grounded frames on SNGS-021. Manual rows carry
`diagnostic_ball_source=manual_diagnostic`. They use the existing confidence
floor of 0.20 as an input placeholder for the scorer. The numeric value is a
marker for a manually verified point. The player CSVs are copied byte for byte.
Pass labels, the ±0.24 s event and 25 px player match tolerances, and the
possession and pass acceptance thresholds are fixed.

## Short timelines

The release and reception columns report confirmed control by the expected
track in each endpoint window. Frame ranges are inclusive. The diagnostic
assistance results describe this experiment and do not estimate production accuracy.

| Labelled pass | Automatic timeline | Diagnostic-assisted timeline | Exact remaining failure |
| --- | --- | --- | --- |
| SNGS-090 122 → 146 | Neither endpoint confirmed. No pass candidate. | Frames 116–128 have verified airborne positions. Frames 147–152 have grounded positions, but reception stays unconfirmed. | There is no grounded release evidence. At reception, the nearest eligible player's projected distance is 6.13–6.52 m on the six grounded samples, above the 1.75 m gate. |
| SNGS-090 363 → 385 | Neither endpoint confirmed. No pass candidate. | The ball is grounded at 363–364. Following the occlusion, track 55 confirms reception at 389–391. | The release has only 0.04 s of consecutive grounded control evidence against the required 0.12 s. The scorer has no confirmed release from which to form the pass candidate. |
| SNGS-021 204 → 243 | Track 9 confirms at 198–199. Track 56 first confirms at 241. Candidate 199 → 241 has 35/43 observations. | Track 9 confirms through 203. Track 56 confirms from 242 through 249. Candidate 203 → 242 is within both event tolerances and has 39/40 observations. | `ball_observation_gap`. Frame 204 is the sole missing sample. The source review marks it uncertain, and the current pass rule requires an observed ball on every sampled frame. |

| Run | Confirmed possession frames, automatic → diagnostic | Accepted labelled passes, automatic → diagnostic |
| --- | ---: | ---: |
| SNGS-090 | 3 → 6 of 310 | 0/2 → 0/2 |
| SNGS-021 | 9 → 16 of 125 | 0/1 → 0/1 |

Both variants scored 0 true positives, 0 false positives, and 3 misses.
Precision is undefined and recall is 0/3. The JSON contains the exact frame
numbers, possession reasons, distances, and candidate decisions. [Scored report](report.json)

**Recommended next experiment.** Test allowing one missing travel sample when
trusted observations bracket it within 0.08 s, the motion across the gap is
plausible, and both endpoints already have confirmed possession. This targets
the single missing SNGS-021 sample while leaving the two SNGS-090 possession
failures subject to the existing control requirements. The diagnostic keeps
the all-samples rule in force, so acceptance after a change is unmeasured.

## Rerun

The cropped retry benchmark's saved `off` and `on` analyzer runs must be present.
Use its `--replay` command first if needed. The commands below reuse the saved
exports and write diagnostic ball, possession, and pass CSVs locally.
[Cropped retry replay command](../crop-retry/README.md#rerun)

```powershell
$root = Join-Path $env:USERPROFILE 'Documents/ChatGPT/football project'
$runs = Join-Path $root 'benchmark-runs'
$out = Join-Path $runs 'pass-endpoint-assistance'
$python = '.venv/Scripts/python.exe'
& $python benchmarks/passes/crop-retry/evaluate.py "$runs" "$runs/ball-crop-retry/endpoint-control-recheck.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ((Get-FileHash "$runs/ball-crop-retry/endpoint-control-recheck.json").Hash -ne (Get-FileHash 'benchmarks/passes/crop-retry/report.json').Hash) {
    throw 'Automatic benchmark changed'
}
foreach ($suffix in '', '-recheck') {
    & $python benchmarks/passes/endpoint-assistance/evaluate.py "$runs" "$out$suffix"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if ((Get-FileHash "$out/report.json").Hash -ne (Get-FileHash "$out-recheck/report.json").Hash) {
    throw 'Endpoint diagnostic changed on repeat'
}
```

The two diagnostic reports reproduced byte for byte. The paired player track
files matched byte for byte on both clips.
