# Task 24 hard-cut review

The local review clip contains 264 frames at 25 FPS (10.56 s), assembled from
real football footage. The edit list supplied reference cut positions before
the detector ran. A sequential decode was reviewed on both sides of each edit
and across a continuous camera pan. The exact source footage hashes, original
frame ranges, and crop are in the [annotations](annotations.json).

| Edited source frames | Footage | View |
| --- | --- | --- |
| 0–115 | SNGS-090, original 210–325 | Wide, including a fast pan over edited frames 17–89 |
| 116–159 | SNGS-045, original 248–291 | Cropped close-up |
| 160–234 | ISSIA-CNR Sequence 1 camera 3, original 95–169 | Fixed wide view |
| 235–263 | SNGS-090, original 210–238 | Replayed excerpt |

Cuts were matched one-to-one within one source frame. Reference and detected
cuts were both at **116, 160, and 235** (4.64 s, 6.40 s, and 9.40 s). All three
cuts matched. There were **0 missed cuts**, **0 false alarms across the clip**, and
**0 false alarms across the 73-frame pan review interval**. These results cover
three deliberately abrupt edits in one assembled clip. They provide no estimate
for broadcast dissolves, graphics transitions, or subtler cuts between similar views.
[Scored report and threshold evidence](report.json)

## Reproduce the review

Run from the repository root with the original Task 12 footage locally available.
The following uses the repository's installed OpenCV encoder. A different encoder
build can produce a different video SHA. The preparation command writes local
labels for the exact reconstructed video and the same edit list.

```powershell
$root = Join-Path $env:USERPROFILE 'Documents/ChatGPT/football project'
$out = Join-Path $root 'benchmark-runs/task-24-hard-cuts'
$record = 'benchmarks/shots/task-24'
& '.venv/Scripts/python.exe' "$record/prepare_clip.py" "$root/benchmark-inputs" "$out/edited.mp4" "$out/annotations.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& '.venv/Scripts/python.exe' shot_cuts.py "$out/edited.mp4" "$out/report.json" --labels "$out/annotations.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& '.venv/Scripts/python.exe' shot_cuts.py "$out/edited.mp4" "$out/recheck.json" --labels "$out/annotations.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ((Get-FileHash "$out/report.json").Hash -ne (Get-FileHash "$out/recheck.json").Hash) { throw 'Cut reports differ' }
```

The report reproduced byte for byte from the saved video and labels. The edited
video, source video, and review contact sheet remain local.
