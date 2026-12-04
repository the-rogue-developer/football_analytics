import { buildPitchMarkers, filterTracks, mediaTime, presentedFrameTime, sampleAtTime, sourceTime } from "./timeline.mjs";

const $ = id => document.getElementById(id);
const video = $("video");
const seek = $("seek");
const play = $("play-toggle");
const teamFilter = $("team-filter");
const trackFilter = $("track-filter");
const canvas = $("pitch");
const ctx = canvas.getContext("2d");
const colours = ["#63dcff", "#ffdc70"];
const neutral = "#e0e9e3";
const seconds = value => `${value.toFixed(2)} s`;
const percent = value => value === null ? "Unavailable" : `${(100 * value).toFixed(1)}%`;

let match;
let pitchMarkers;
let currentSample;
let renderedSample;
let videoFrameHandle;

function showError(message) {
  $("error").hidden = false;
  $("error").textContent = message;
}

function teamColour(team) {
  return colours[match.teams.indexOf(team)] ?? neutral;
}

function drawPitch(tracks) {
  const { length_m: length, width_m: width } = match.pitch;
  const pad = 16;
  const scale = Math.min((canvas.width - 2 * pad) / length, (canvas.height - 2 * pad) / width);
  const left = (canvas.width - length * scale) / 2;
  const top = (canvas.height - width * scale) / 2;
  const x = value => left + value * scale;
  const y = value => top + value * scale;
  ctx.fillStyle = "#143227";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  for (let band = 0; band < 10; band += 1) {
    ctx.fillStyle = band % 2 ? "#1f513d" : "#245943";
    ctx.fillRect(x(band * length / 10), top, length * scale / 10, width * scale);
  }
  ctx.strokeStyle = "#adccbc";
  ctx.lineWidth = 1.25;
  ctx.strokeRect(left, top, length * scale, width * scale);
  ctx.beginPath();
  ctx.moveTo(x(length / 2), top);
  ctx.lineTo(x(length / 2), y(width));
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(x(length / 2), y(width / 2), Math.min(9.15, width / 2, length / 2) * scale, 0, 2 * Math.PI);
  ctx.stroke();
  if (length > 33 && width > 40.32) {
    for (const [depth, halfSpan] of [[16.5, 20.16], [5.5, 9.16]]) {
      for (const edge of [0, length - depth]) {
        ctx.strokeRect(x(edge), y(width / 2 - halfSpan), depth * scale, 2 * halfSpan * scale);
      }
    }
  }

  ctx.font = "bold 12px system-ui";
  ctx.textBaseline = "middle";
  for (const track of tracks) {
    ctx.globalAlpha = track.interpolated ? 0.6 : 1;
    const [mx, my] = track.pitch;
    const px = x(mx);
    const py = y(my);
    ctx.fillStyle = teamColour(track.team);
    ctx.strokeStyle = "#10171b";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(px, py, 5.75, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
    const labelWidth = ctx.measureText(track.id).width;
    const labelX = Math.min(px + 9, canvas.width - labelWidth - 6);
    ctx.lineWidth = 3;
    ctx.strokeText(track.id, labelX, py);
    ctx.fillText(track.id, labelX, py);
  }
  ctx.globalAlpha = 1;
  const interpolatedCount = tracks.filter(track => track.interpolated).length;
  canvas.dataset.markerCount = String(tracks.length);
  canvas.dataset.interpolatedCount = String(interpolatedCount);
  const observedCount = tracks.length - interpolatedCount;
  const estimated = interpolatedCount ? ` and ${interpolatedCount} interpolated tracks` : "";
  canvas.setAttribute("aria-label", `Top-down pitch with ${observedCount} mapped tracks${estimated}`);
}

function text(id, value) {
  const element = $(id);
  if (element.textContent !== value) element.textContent = value;
}

function updatePitch(sample, force = false) {
  if (sample === renderedSample && !force) return;
  renderedSample = sample;
  const visible = filterTracks(sample?.tracks ?? [], teamFilter.value, trackFilter.value);
  const mapped = visible.filter(track => track.pitch !== null);
  const markers = filterTracks(pitchMarkers.get(sample) ?? [], teamFilter.value, trackFilter.value);
  drawPitch(markers);

  const pitchMessage = $("pitch-message");
  const frame = $("source-frame");
  frame.dataset.sourceFrame = sample?.source_frame ?? "";
  text("source-frame", sample ? `Source frame ${sample.source_frame}` : "Source frame —");
  text("visible-count", sample ? String(visible.length) : "—");
  text("mapped-count", sample ? String(mapped.length) : "—");
  pitchMessage.hidden = markers.length !== 0;
  const available = Boolean(sample?.mapping_usable);
  $("mapping-quality").dataset.usable = String(available);

  if (!sample) {
    text("pitch-message", video.seeking ? "Seeking…" : "Waiting for the video");
    text("mapping-quality", "");
    $("outfield-counts").replaceChildren();
    return;
  }
  const status = sample.mapping_quality.replaceAll("_", " ");
  if (sample.shot_kind && sample.shot_kind !== "wide") {
    text("mapping-quality", `Excluded ${sample.shot_kind.replaceAll("_", " ")}`);
    text("pitch-message", "This shot is excluded from tactical analysis");
    $("outfield-counts").replaceChildren();
    return;
  }
  if (available) {
    text("mapping-quality", `Mapping usable · ${status}`);
    text("pitch-message", visible.length ? "No visible tracks have usable pitch coordinates" : "No tracks match this frame and filter");
  } else {
    text("mapping-quality", `No usable pitch mapping · ${status}`);
    text("pitch-message", "No usable pitch mapping");
  }

  const expected = match.coverage.expected_outfield_per_team;
  const labels = match.teams.map(team => {
    const span = document.createElement("span");
    const dot = document.createElement("span");
    dot.textContent = "● ";
    dot.style.color = teamColour(team);
    dot.setAttribute("aria-hidden", "true");
    const count = sample.tracks.filter(track => track.team === team && track.role === "player").length;
    span.append(dot, `${team} ${sample.mapping_quality === "unprocessed" ? "—" : count}/${expected}`);
    return span;
  });
  $("outfield-counts").replaceChildren("Visible outfield · ", labels[0], "   ", labels[1]);
}

function showTime(time) {
  if (video.seeking) {
    currentSample = null;
    updatePitch(null);
    return;
  }
  if (time >= match.end_s) {
    video.pause();
    video.currentTime = mediaTime(match, match.last_video_frame_s);
    return;
  }
  currentSample = sampleAtTime(match, time);
  updatePitch(currentSample);
  text("playhead", seconds(time));
  seek.value = time;
  seek.setAttribute("aria-valuetext", seconds(time));
}

function queueVideoFrame() {
  if (typeof video.requestVideoFrameCallback !== "function" || videoFrameHandle !== undefined) return;
  videoFrameHandle = video.requestVideoFrameCallback((_, metadata) => {
    videoFrameHandle = undefined;
    if (!video.paused) {
      showTime(presentedFrameTime(match, metadata.mediaTime));
      if (!video.paused) queueVideoFrame();
    }
  });
}

function updateTrackOptions() {
  const selected = trackFilter.value;
  const available = filterTracks(match.tracks, teamFilter.value, "");
  trackFilter.replaceChildren(new Option("All tracks", ""),
    ...available.map(track => new Option(track.id, track.id)));
  trackFilter.value = available.some(track => track.id === selected) ? selected : "";
}

function coverageItem(label, data) {
  const item = document.createElement("div");
  const title = document.createElement("dt");
  const value = document.createElement("dd");
  title.textContent = label;
  value.textContent = data;
  item.append(title, value);
  return item;
}

function initialize(data) {
  match = data;
  pitchMarkers = buildPitchMarkers(match.timeline);
  $("pitch-marker-guide").hidden = !Array.from(pitchMarkers.values()).some(
    markers => markers.some(track => track.interpolated));
  document.title = `${match.title} · Football match viewer`;
  text("match-name", match.title);
  text("clip-info", `${match.timeline.length} scheduled samples · ${match.source_fps} source FPS · Stride ${match.stride}`);
  for (const team of match.teams) teamFilter.add(new Option(team, team));
  if (match.tracks.some(track => track.team === "unknown")) teamFilter.add(new Option("Unknown team", "unknown"));
  updateTrackOptions();
  const mapping = match.coverage.mapping;
  $("coverage").append(
    coverageItem("Usable mapping time", `${mapping.usable_seconds.toFixed(2)} / ${seconds(mapping.eligible_seconds ?? mapping.scheduled_seconds)}`),
    coverageItem("Usable mapping frames", `${mapping.usable_frames} / ${mapping.eligible_frames ?? mapping.scheduled_frames}`),
    ...(match.shots ? [coverageItem("Eligible wide-view time", `${seconds(mapping.eligible_seconds)} / ${seconds(mapping.scheduled_seconds)}`)] : []),
    ...match.teams.map(team => coverageItem(`${team} outfield coverage`, percent(match.coverage.outfield_fractions[team]))),
  );
  updatePitch(null, true);
  seek.min = match.start_s;
  seek.max = match.last_video_frame_s;
  seek.step = 1 / match.source_fps;
  seek.value = match.start_s;
  text("start-time", seconds(match.start_s));
  text("end-time", seconds(match.last_video_frame_s));

  video.addEventListener("loadedmetadata", () => {
    if (sourceTime(match, video.duration) <= match.last_video_frame_s + 1e-7) {
      showError("The browser video timeline ends before the last scheduled source frame.");
      return;
    }
    video.currentTime = mediaTime(match, match.start_s);
    showTime(sourceTime(match, video.currentTime));
    play.disabled = false;
    seek.disabled = match.last_video_frame_s === match.start_s;
  });
  video.addEventListener("play", () => {
    text("play-toggle", "Pause");
    queueVideoFrame();
  });
  video.addEventListener("pause", () => {
    text("play-toggle", "Play");
    if (videoFrameHandle !== undefined) {
      video.cancelVideoFrameCallback(videoFrameHandle);
      videoFrameHandle = undefined;
    }
    showTime(sourceTime(match, video.currentTime));
  });
  for (const event of ["seeking", "seeked", "ended"]) {
    video.addEventListener(event, () => showTime(sourceTime(match, video.currentTime)));
  }
  video.addEventListener("timeupdate", () => {
    if (video.paused || typeof video.requestVideoFrameCallback !== "function") {
      showTime(sourceTime(match, video.currentTime));
    }
  });
  video.addEventListener("error", () => {
    showError("Unable to play the source video. Check that the browser supports its container and codec.");
    play.disabled = seek.disabled = true;
  });
  play.addEventListener("click", async () => {
    if (!video.paused) {
      video.pause();
      return;
    }
    if (sourceTime(match, video.currentTime) >= match.last_video_frame_s - 1e-7) {
      video.currentTime = mediaTime(match, match.start_s);
    }
    try {
      await video.play();
    } catch (error) {
      if (error.name !== "AbortError") showError(`Playback failed. ${error.message}`);
    }
  });
  seek.addEventListener("input", () => {
    video.currentTime = mediaTime(match, Number(seek.value));
    showTime(sourceTime(match, video.currentTime));
  });
  teamFilter.addEventListener("change", () => {
    updateTrackOptions();
    updatePitch(currentSample, true);
  });
  trackFilter.addEventListener("change", () => updatePitch(currentSample, true));
  video.src = "/video";
}

try {
  const response = await fetch("/match.json");
  if (!response.ok) throw new Error("Unable to load the saved match data.");
  initialize(await response.json());
} catch (error) {
  showError(error.message);
}
