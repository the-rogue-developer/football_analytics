// Resolve the current original-video time against the saved sampled timeline.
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
  if (!Number.isFinite(time) || time < match.start_s - 1e-7 || time >= match.end_s) return null;
  let left = 0;
  let right = match.timeline.length;
  while (left < right) {
    const middle = Math.floor((left + right) / 2);
    if (match.timeline[middle].timestamp_s <= time + 1e-7) left = middle + 1;
    else right = middle;
  }
  const sample = match.timeline[left - 1] ?? null;
  if (!match.shots) return sample;
  const frame = Math.floor(time * match.source_fps + 1e-7);
  const shot = match.shots.find(item => item.start_source_frame <= frame && frame < item.end_source_frame_exclusive);
  if (!shot || sample?.shot_id === shot.start_source_frame) return sample;
  // An edit can begin between two scheduled samples. Never show the previous shot's tracks here.
  return {source_frame: frame, shot_id: shot.start_source_frame, shot_kind: shot.kind,
          mapping_usable: false, mapping_quality: shot.kind === "wide" ? "unprocessed" : "excluded", tracks: []};
}

export function filterTracks(tracks, team, trackId) {
  return tracks.filter(track => (!team || track.team === team) && (!trackId || track.id === trackId));
}
