"""Local registration of painted pitch markings to a metrically defined template."""

import math

import cv2
import numpy as np


POLICY = {
    "version": 1,
    "max_image_width": 960,
    "search_radius_px": 12,
    "min_contrast": 10,
    "min_mark_support": 0.40,
    "min_circle_quadrant_support": 0.30,
    "min_inliers": 24,
    "min_hull_fraction": 0.025,
    "max_residual_px": 1.5,
    "max_sample_shift_px": 26,
}


def _template(length, width):
    """Return equally spaced points and tangents, grouped by painted marking."""
    marks = {}

    def line(name, first, last):
        first, last = np.asarray(first), np.asarray(last)
        vector = last - first
        size = max(2, math.ceil(np.linalg.norm(vector) / 0.85))
        points = first + np.linspace(0.04, 0.96, size)[:, None] * vector
        marks[name] = (points, np.broadcast_to(vector / np.linalg.norm(vector), points.shape))

    line("touchline_near", (0, width), (length, width))
    line("touchline_far", (0, 0), (length, 0))
    line("halfway", (length / 2, 0), (length / 2, width))
    for end, x, direction in (("left", 0, 1), ("right", length, -1)):
        line(f"{end}_goal_line", (x, 0), (x, width))
        for name, depth, span in (("penalty", 16.5, 40.32), ("goal_area", 5.5, 18.32)):
            inner = x + direction * depth
            low, high = (width - span) / 2, (width + span) / 2
            line(f"{end}_{name}_front", (inner, low), (inner, high))
            line(f"{end}_{name}_near", (x, high), (inner, high))
            line(f"{end}_{name}_far", (x, low), (inner, low))
    for quadrant in range(4):
        # Avoid the intersection with the halfway stripe and use the actual curved parts.
        angles = quadrant * np.pi / 2 + np.linspace(0.14, np.pi / 2 - 0.14, 16)
        vectors = np.column_stack((np.cos(angles), np.sin(angles)))
        circle = np.array([length / 2, width / 2]) + 9.15 * vectors
        marks[f"circle_{quadrant}"] = (circle, vectors[:, ::-1] * [-1, 1])
    return marks


def _paint_signal(frame, mask, size):
    image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    # White paint raises all three channels. The opening removes narrow bright
    # stripes while retaining broad changes such as sunlight and mowing bands.
    light = image.min(axis=2)
    signal = cv2.morphologyEx(light, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    pitch = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    corridor = cv2.dilate(pitch, np.ones((9, 9), np.uint8))
    return signal * (corridor != 0)


def _project_mark(inverse, points, tangents):
    # Compute directions from the local projection, including foreshortening.
    ends = np.stack((points, points + 0.2 * tangents)).reshape(-1, 2)
    homogeneous = np.column_stack((ends, np.ones(len(ends)))) @ inverse.T
    if (not np.isfinite(homogeneous).all() or np.any(np.abs(homogeneous[:, 2]) < 1e-10)):
        return None, None
    projected = (homogeneous[:, :2] / homogeneous[:, 2:]).reshape(2, -1, 2)
    line = projected[1] - projected[0]
    norms = np.linalg.norm(line, axis=1)
    if (norms < 1e-6).any():
        return None, None
    return projected[0], line[:, ::-1] * [-1, 1] / norms[:, None]


def _correspondences(inverse, template, signal, radius):
    """Find local paint ridges along each projected marking's image normal."""
    height, width = signal.shape
    offsets = np.arange(-radius, radius + 1, dtype=float)
    matches, support = {}, {}
    for name, (points, tangents) in template.items():
        image, normals = _project_mark(inverse, points, tangents)
        if image is None:
            continue
        visible = ((image >= [3, 3]) & (image < [width - 3, height - 3])).all(axis=1)
        image, normals = image[visible], normals[visible]
        if not len(image):
            continue
        strip = (image[:, None, :] + normals[:, None, :] * offsets[:, None]).astype(np.float32)
        response = cv2.remap(signal, strip[..., 0], strip[..., 1], cv2.INTER_LINEAR)
        # Prefer nearby ridges. Use image-tangent samples to suppress isolated bright pixels.
        side = normals[:, ::-1] * [1, -1]
        before, after = (strip + delta * side[:, None, :].astype(np.float32) for delta in (-2, 2))
        neighbouring = [cv2.remap(signal, coords[..., 0], coords[..., 1], cv2.INTER_LINEAR)
                        for coords in (before, after)]
        response = np.minimum(response, np.maximum(*neighbouring))
        ridge = response.astype(float) / (1 + 0.12 * offsets ** 2)
        best = np.argmax(ridge, axis=1)
        peak = response[np.arange(len(best)), best]
        hit = peak >= POLICY["min_contrast"]
        # Require a cluster of samples on the same marking, rather than isolated bright objects.
        support[name] = [int(hit.sum()), int(visible.sum())]
        if hit.sum() >= 4:
            matches[name] = (image[hit], normals[hit], offsets[best[hit]])
    return matches, support


def _supported(support):
    return {name for name, (count, visible) in support.items()
            if count >= 4 and count / visible >= POLICY["min_mark_support"]}


def _identifiable(support):
    marks = _supported(support)
    circle = {quadrant for quadrant in range(4) if f"circle_{quadrant}" in marks
              and support[f"circle_{quadrant}"][0] / 16 >= POLICY["min_circle_quadrant_support"]}
    # Goal-area and penalty-area patterns repeat at both ends. Require evidence of
    # the halfway stripe and circle on both sides to identify the middle of the pitch.
    return ("halfway" in marks and bool(circle & {0, 3}) and bool(circle & {1, 2})
            and any(name.startswith("touchline_") or name.endswith(("_near", "_far")) for name in marks))


def _fit_correction(image, normals, displacement, size):
    scale = size[0]
    centre = np.asarray(size) / 2
    x, y = ((image - centre) / scale).T
    nx, ny = normals.T
    step = displacement / scale
    target = nx * x + ny * y + step
    system = np.column_stack((nx * x, nx * y, nx, ny * x, ny * y, ny, -target * x, -target * y))
    _, _, rank, singular = np.linalg.lstsq(system, step, rcond=None)
    if rank != 8 or singular[-1] < singular[0] / 1000:
        return None
    # Damp poorly constrained projective changes and downweight distant ridge matches.
    penalty = 0.05 * np.sqrt(len(step)) * np.diag([0.5, 0.5, 0, 0.5, 0.5, 0, 1, 1])
    weights = np.ones(len(step))
    for _ in range(3):
        values = np.linalg.lstsq(np.vstack((system * weights[:, None], penalty)),
                                np.r_[step * weights, np.zeros(8)], rcond=None)[0]
        weights = 1 / np.sqrt(1 + ((system @ values - step) * scale / 2.5) ** 2)
    matrix = (np.r_[values, 0].reshape(3, 3) + np.eye(3))
    normalise = np.array([[1 / scale, 0, -centre[0] / scale],
                          [0, 1 / scale, -centre[1] / scale], [0, 0, 1]])
    return np.linalg.inv(normalise) @ matrix @ normalise


def estimate_anchor(frame, mask, seed, length, width):
    """Fit an image-to-pitch anchor near the trusted camera estimate, with an audit."""
    evidence = {"status": "rejected", "reason": "ambiguous_markings", "inlier_count": 0,
                "inlier_coverage": 0.0, "residual_px": None, "support": {}}
    # The box markings require a regulation-sized template with separate boxes.
    if length <= 33 or width <= 40.32:
        return None, dict(evidence, reason="unsupported_pitch_dimensions")
    height, pixels = frame.shape[:2]
    scale = min(1, POLICY["max_image_width"] / pixels)
    size = (round(pixels * scale), round(height * scale))
    resize = np.diag([size[0] / pixels, size[1] / height, 1.0])
    initial = resize @ np.linalg.inv(seed)
    inverse = initial.copy()
    signal = _paint_signal(frame, mask, size)
    template = _template(length, width)

    for radius in (POLICY["search_radius_px"], 8, 6, 4, 3):
        matches, support = _correspondences(inverse, template, signal, radius)
        evidence["support"] = support
        if not _identifiable(support):
            return None, evidence
        usable = [matches[name] for name in _supported(support)]
        image, normals, displacement = (np.concatenate(part) for part in zip(*usable))
        correction = _fit_correction(image, normals, displacement, size)
        if correction is None:
            return None, dict(evidence, reason="ill_conditioned_fit")
        shifted = cv2.perspectiveTransform(image[None, :, :], correction)[0]
        if not np.isfinite(shifted).all():
            return None, dict(evidence, reason="invalid_geometry")
        shift = np.linalg.norm(shifted - image, axis=1).max()
        if shift > radius:
            correction = np.eye(3) + (correction / correction[2, 2] - np.eye(3)) * (radius / shift)
        inverse = correction @ inverse

    matches, support = _correspondences(inverse, template, signal, 3)
    evidence["support"] = support
    if not _identifiable(support):
        return None, evidence
    usable = [matches[name] for name in _supported(support)]
    image, _, displacement = (np.concatenate(part) for part in zip(*usable))
    coverage = cv2.contourArea(cv2.convexHull(image.astype(np.float32))) / signal.size
    residual = float(np.sqrt(np.mean(displacement ** 2)))
    evidence.update(inlier_count=len(image), inlier_coverage=coverage, residual_px=residual / scale)
    if len(image) < POLICY["min_inliers"]:
        return None, dict(evidence, reason="too_few_inliers")
    if len(image) < POLICY["min_inliers"] or coverage < POLICY["min_hull_fraction"]:
        return None, dict(evidence, reason="poor_spread")
    if residual > POLICY["max_residual_px"]:
        return None, dict(evidence, reason="high_residual")
    correction = inverse @ np.linalg.inv(initial)
    try:
        inverse_fit = np.linalg.inv(inverse)
    except np.linalg.LinAlgError:
        return None, dict(evidence, reason="invalid_geometry")
    originals = cv2.perspectiveTransform(image[None, :, :], initial @ inverse_fit)[0]
    shift = float(np.linalg.norm(originals - image, axis=1).max())
    if not math.isfinite(shift):
        return None, dict(evidence, reason="invalid_geometry")
    evidence["max_shift_px"] = shift / scale
    if shift > POLICY["max_sample_shift_px"]:
        return None, dict(evidence, reason="large_template_correction")
    return inverse_fit @ resize, dict(evidence, status="accepted", reason="template_fit")
