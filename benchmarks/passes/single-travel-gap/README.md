# Single travel gap evaluation

The replay holds the saved ball, possession, and player exports fixed and
scores each automatic and diagnostic-assisted variant of the three frozen
pass labels with the rule off and on. The automatic inputs are the crop-enabled
ball tracks with the previously fixed ground review. The assisted inputs add
source-verified positions near the endpoints. The strict scores and coverage
reproduce the preceding diagnostic. [Frozen diagnostic inputs](../endpoint-assistance/README.md)

| Frozen pass | Automatic, off → on | Diagnostic-assisted, off → on |
| --- | --- | --- |
| SNGS-090 122 → 146 | Missed → missed | Missed → missed. No confirmed possession at the airborne release or at reception. |
| SNGS-090 363 → 385 | Missed → missed | Missed → missed. Reception confirms, but release control still falls short of the dwell requirement. |
| SNGS-021 204 → 243 | Missed → missed. Candidate 199 → 241 has 35/43 observed travel samples. | Missed → accepted. Candidate 203 → 242 has 39/40 observed samples. The missing frame 204 is bracketed by frames 203 and 205 at 0.08 s. |

Automatic recall stayed **0/3**. Assisted recall rose from **0/3 to 1/3**.
The accepted SNGS-021 event matched the original label within ±0.24 s at both
ends. It met the existing motion and downstream acceptance checks. Frame 204
retained its `missing` status and the paired input hashes were identical.
[Scored events, counts, and input hashes](report.json)

## Independent false-pass check

SNGS-045 from the separate Task 22 possession run was reviewed against source
footage before looking at the pass outputs. The 46 scored release frames
(224–269 inclusive) show a loose ball followed by a same-player carry under
pressure. The subsequent kick falls outside the scored interval. The reviewer
found zero completed passes. Both settings produced **0 false passes**. The
interval contained no candidate released within its bounds, so it did not
exercise the new exception on a near-pass.
[Independent no-pass labels](SNGS-045-negative-labels.json)

**Default decision.** Keep the rule opt-in. The evidence shows one recovered
pass with manual endpoint assistance and no increase in automatic recall. The
single negative interval provides limited evidence on false-pass risk when an
automatic candidate actually reaches the gap check.

## Rerun

Use the local saved crop retry, endpoint assistance, and SNGS-045 Task 22 runs.
The evaluator replays possession and pass scoring from those exports without
model inference. [Crop retry setup](../crop-retry/README.md#rerun) · [Assisted setup](../endpoint-assistance/README.md#rerun) · [SNGS-045 setup](../../possession/task-22/README.md#rerun)

```powershell
$root = Join-Path $env:USERPROFILE 'Documents/ChatGPT/football project'
$runs = Join-Path $root 'benchmark-runs'
$out = Join-Path $runs 'pass-single-travel-gap'
$script = 'benchmarks/passes/single-travel-gap/evaluate.py'
foreach ($suffix in '', '-recheck') {
    & '.venv/Scripts/python.exe' $script "$runs" "$out$suffix"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if ((Get-FileHash "$out/report.json").Hash -ne (Get-FileHash "$out-recheck/report.json").Hash) {
    throw 'Replay reports differ'
}
```
