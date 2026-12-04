// Resolve the current original-video time against the saved sampled timeline.
const SEEK_TOLERANCE_S = 1e-5;

export function sourceTime(match, mediaTime) {
  return match.video_origin_s + mediaTime;
}

export function mediaTime(match, time) {
  return time - match.video_origin_s;
}

export function presentedFrameTime(match, time) {
  // WebM timestamps may round to milliseconds. Recover the original CFR frame clock.
  return Math.round(sourceTime(match, time) * match.source_fps) / match.source_fps;
}

export function sampleAtTime(match, time) {
  if (!Number.isFinite(time) || time < match.start_s - SEEK_TOLERANCE_S || time >= match.end_s) return null;
  let left = 0;
  let right = match.timeline.length;
  while (left < right) {
    const middle = Math.floor((left + right) / 2);
    // After a seek, the media clock can land a few microseconds before the requested frame.
    if (match.timeline[middle].timestamp_s <= time + SEEK_TOLERANCE_S) left = middle + 1;
    else right = middle;
  }
  const sample = match.timeline[left - 1] ?? null;
  if (!match.shots) return sample;
  const frame = Math.floor((time + SEEK_TOLERANCE_S) * match.source_fps);
  const shot = match.shots.find(item => item.start_source_frame <= frame && frame < item.end_source_frame_exclusive);
  if (!shot || sample?.shot_id === shot.start_source_frame) return sample;
  // An edit can begin between two scheduled samples. Never show the previous shot's tracks here.
  return {source_frame: frame, shot_id: shot.start_source_frame, shot_kind: shot.kind,
          mapping_usable: false, mapping_quality: shot.kind === "wide" ? "unprocessed" : "excluded", tracks: []};
}

export function filterTracks(tracks, team, trackId) {
  return tracks.filter(track => (!team || track.team === team) && (!trackId || track.id === trackId));
}

const MAX_MARKER_GAP_S = 0.24;
const MAX_MARKER_DISPLACEMENT_M = 3;

// Build display-only positions from the saved timeline so seeking gives the same result as playback.
export function buildPitchMarkers(timeline) {
  const frames = new Map();
  const previousById = new Map();
  let shotId;
  for (const [index, sample] of timeline.entries()) {
    const markers = [];
    frames.set(sample, markers);
    if (!sample.mapping_usable || sample.shot_id !== shotId || sample.mapping_quality === "calibrated") {
      previousById.clear();
    }
    shotId = sample.shot_id;
    if (!sample.mapping_usable) continue;

    for (const track of sample.tracks) {
      if (track.pitch === null) {
        previousById.delete(track.id);
        continue;
      }
      markers.push(track);
      const previous = previousById.get(track.id);
      previousById.set(track.id, {index, timestamp: sample.timestamp_s, track});
      if (!previous || previous.index + 1 === index ||
          previous.track.team !== track.team || previous.track.role !== track.role) continue;

      const elapsed = sample.timestamp_s - previous.timestamp;
      const [x, y] = previous.track.pitch;
      const dx = track.pitch[0] - x;
      const dy = track.pitch[1] - y;
      if (elapsed > MAX_MARKER_GAP_S + 1e-7 || Math.hypot(dx, dy) > MAX_MARKER_DISPLACEMENT_M) continue;

      for (let missing = previous.index + 1; missing < index; missing += 1) {
        const frame = timeline[missing];
        const fraction = (frame.timestamp_s - previous.timestamp) / elapsed;
        frames.get(frame).push({...track, pitch: [x + fraction * dx, y + fraction * dy], interpolated: true});
      }
    }
  }
  return frames;
}
