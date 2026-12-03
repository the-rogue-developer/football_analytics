# ISSIA-CNR Sequence 1, camera 3 baseline

Pipeline commit `fc5445dcb67ff19ce0d9550360e218e81b2b8b32`. The analyzer, evaluator,
pipeline, and tracker YAML matched that revision. This is a fixed camera looking across
midfield, with a limited view of the pitch.

The original camera 3 AVI, XGTF, calibration reference BMP, and review images are stored
outside Git in the input folder named by [the config](config.json). The camera 3 files were
read from the [footage ZIP](https://www.dropbox.com/s/3zhms9iv4gy3k81/Sequences.zip?dl=1)
and [annotations ZIP](https://www.dropbox.com/s/apad4qjg2r9e4ma/Annotation.zip?dl=1).
The [dataset publisher](https://pspagnolo.jimdofree.com/download/) lists non-commercial
research terms and requests citation of D'Orazio et al., *A Semi-Automatic System for
Ground Truth Generation of Soccer Video Sequences*, AVSS 2009.

| Filename | SHA-256 |
|---|---|
| `Film Role-0 ID-3 T-2 m00s00-000-m00s00-185.avi` | `b2d75f42d12c51a19be354e2ae428a55a767a03c048f6778d70ef221e33a380b` |
| `Film Role-0 ID-3 T-0 m00s00-026-m00s01-020.xgtf` | `93a39dfcf3fe37b8bf015aa049fa2389c501b92333b6e6a9f8d5606d314535b2` |

## Frame and label alignment

OpenCV 5.1.0.95 decoded the AVI sequentially to EOF at 2,999 frames, 1920 x 1080,
and 25 FPS. The AVI header reports 3,002 frames. The analyzer uses the original AVI with
`start=0`, `n_frames=2999`, and `stride=1`. Source frames 0 and 2998 start at 0.00 s
and 119.92 s.

Read integer `j` from an XGTF `framespan` as the label index. Apply its box to zero-based
source frame `j - 8`. Overlays on source frames 400, 1500, 2900, and 2998 compare label
indices at offsets 0, 8, 9, and 24. The first two foreground checks peak at +8, and the late
window marginally favours +9. The +8 overlays line up with the visible players across the
clip, with some late boxes requiring manual correction or omission. The published
[FootAndBall reader](https://github.com/jac99/FootAndBall/blob/master/data/issia_utils.py)
also subtracts eight from the label index.

[Alignment evidence](alignment.json) includes the offset scores, overlay filenames and
hashes, and the review decision for each selected box. Full-resolution overlays live under
`alignment-overlays` in the local input folder. All label review used the source images
without inspecting the pipeline tracks. Imported observations use XGTF box bottom centres
and original persistent IDs. Outfield teams were reviewed from white-and-black and
blue-and-yellow kits. Red officials and unverified or occluded observations were omitted.
There are 122 imported observations and five hand-marked foot positions. Three of the
manual labels cover source frames 75 and 180 before the XGTF player labels begin. The
other two correct the foot positions of visibly identifiable players on source frame 2998.

## Pitch geometry and evaluation

The run uses the nominal 105 x 68 m pitch template shared with SNGS-090, consistent with
the [Lega Serie A Friuli pitch specification](https://img.legaseriea.it/vimages/68c2c0c5/37%20-%20Impianti%20Sportivi%20Ufficiali%20Serie%20A%20Enilive%2025-26.pdf#page=2).
The original archive contains the reference image but lacks a metric survey for this
recording. The far touchline at the image-left goal line is the origin. The x-axis runs
along the length to camera-right and the y-axis runs from the far touchline towards the camera.

On frame 0, the anchors are the two halfway-line touchline intersections and the two
lateral endpoints of the centre-circle diameter parallel to the touchlines. The
[ISSIA-3D camera parameters](https://github.com/mguti97/SoccerNet-v3D#issia-3d)
helped identify that diameter. The final image coordinates were placed on the original
frame's paint, and the template uses the [IFAB 9.15 m radius](https://www.theifab.com/laws/latest/the-field-of-play/).
The two intersections of the circle with the halfway line and the centre spot are separate
held-out physical points. Their locations were reviewed on frames 0, 75, 180, 400, 750, 1125,
1500, 1875, 2250, 2625, 2900, and 2998. Two partly occluded landmark observations were
omitted. Neither the published camera matrix nor the saved pipeline homographies supplied
the evaluation pixels.

## Detector and kit assignments

The run used CPU YOLO11s, image size 1280, confidence 0.20, the same model and tracker YAML
hashes as SNGS-090, and a 25 px image-foot gate. Kit assignment used the contact sheet and
25 px image-foot matches on non-evaluation frames.

Six clusters were fitted from 220 crops on 14 sampled frames.
Labelled non-evaluation assignment frames were 461, 691, 922, 1153, 1383, 1614, 1844, 2075, 2306, 2536, 2767.

| Cluster | Contact sheet | Non-evaluation label matches | Assigned label |
|---|---|---|---|
| 0 | White-and-black outfield kits | 28 white-black | `white-black` |
| 1 | Dark blue-and-yellow outfield kits | 26 blue-yellow, 3 other | `blue-yellow` |
| 2 | Bright white-and-black outfield kits | 30 white-black | `white-black` |
| 3 | Red officials | 9 other | `other` |
| 4 | Striped white-and-black outfield kits | 20 white-black | `white-black` |
| 5 | Blue-and-yellow outfield kits with some background spill | 40 blue-yellow | `blue-yellow` |

## Rerun

From the repository root, with the pinned pipeline and the original input files in place.
If the AVI or model files move, update the config paths and verify the original hashes.
Use the recorded config and annotations to restore the copies in the input folder if needed.

```powershell
$root = 'C:\Users\Ritikesh\Documents\ChatGPT\football project'
$inputs = Join-Path $root 'benchmark-inputs\ISSIA-CNR-S1-C3'
$output = Join-Path $root 'benchmark-runs\ISSIA-CNR-S1-C3'
$env:YOLO_CONFIG_DIR = Join-Path $root 'benchmark-runtime\ultralytics-config'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
& '.venv\Scripts\python.exe' -B -u analyze.py (Join-Path $inputs 'config.json') $output
& '.venv\Scripts\python.exe' -B benchmark.py $output (Join-Path $inputs 'annotations.json') --max-match-px 25 --out (Join-Path $output 'report.json')
& '.venv\Scripts\python.exe' -B benchmark.py $output (Join-Path $inputs 'annotations.json') --max-match-px 25 --out (Join-Path $output 'report-reproduced.json')
Get-FileHash (Join-Path $output 'report.json'),(Join-Path $output 'report-reproduced.json')
```

The analyzer can reuse its completed detection cache. Keep `run.json`, `tracks.csv`, and
the tracking checkpoint named in the manifest to reproduce the evaluator report.

## Results

| Metric | Result | Sample count |
|---|---:|---|
| Median held-out pitch error | 0.51 m | 34 projected landmarks |
| 95th-percentile held-out pitch error | 1.05 m | 34 projected landmarks |
| Mapping coverage | 100.0% | 2999 of 2999 scheduled frames |
| Landmark projection coverage | 100.0% | 34 of 34 held-out landmark labels |
| Player match coverage | 99.2% | 126 of 127 observations |
| ID switches | 59 | 106 matched-observation comparisons |
| Team accuracy | 94.4% | 119 of 126 matched observations |

There were 180 exported candidates on 11 reviewed player frames.
One labelled observation was unmatched, and 54 candidates were unassigned.
The minimap decoded to 2,999 frames at 25 FPS. Its source panel was checked against the
sequentially decoded AVI at the start, the end, and intermediate frames. All exported
track timestamps were checked against the original frame index. The evaluator produced
byte-identical results on two passes. See [report.json](report.json) for the unrounded values.

| Clip | Camera | Median / p95 pitch error | Mapping coverage | Player matches | ID switches / comparisons | Correct team / matched |
|---|---|---:|---:|---:|---:|---:|
| SNGS-021 | Main broadcast | 3.80 / 5.25 m | 400/400 | 121/125 | 10/104 | 117/121 |
| SNGS-045 | Main broadcast | 2.65 / 7.87 m | 400/400 | 140/145 | 22/120 | 140/140 |
| SNGS-090 | Main broadcast | 2.05 / 6.81 m | 400/400 | 106/107 | 19/86 | 97/106 |
| ISSIA-CNR-S1-C3 | Fixed midfield | 0.51 / 1.05 m | 2999/2999 | 126/127 | 59/106 | 119/126 |

The same matching threshold, frame rate, detector settings, and tracker were used for all
four clips. The ISSIA-CNR view is fixed and spans roughly 120 s. It tests longer tracking
continuity and mapping drift with a fixed camera. Its landmark sample repeats three
points along the halfway line. Its player labels cover a reviewed subset with several manual
corrections. The short broadcast clips offer shorter ID comparison intervals and different
landmark locations. These differences matter when comparing the error and accuracy columns.
