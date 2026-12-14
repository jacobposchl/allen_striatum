"""Neural coverage and explicit repairs for the annotated NWB delivery."""
import numpy as np

from src.data.intervals import intersect, merge


def recording_timing(source, item):
    times = np.asarray(source["units/spike_times"][:], float)
    if not len(times) or not np.isfinite(times).all():
        raise ValueError("Finite spikes are required to establish neural coverage")
    ordered = np.sort(times)
    group = source["intervals/epochs"]
    tags = group["tags"][:]
    ends = group["tags_index"][:]
    epochs, original, begin = {}, [], 0
    for start, end, index in zip(group["start_time"][:], group["stop_time"][:], ends):
        for tag in tags[begin:int(index)]:
            tag = str(tag)
            original.append(dict(tag=tag, start=float(start), end=float(end)))
            if np.isfinite([start, end]).all() and end > start:
                epochs.setdefault(tag, []).append([float(start), float(end)])
            elif tag != "optotagging":
                raise ValueError(f"Invalid {tag} epoch")
        begin = int(index)
    if "baseline" not in epochs or "behavior" not in epochs:
        raise ValueError("Baseline and behavior epochs are required")
    low = min(epochs["baseline"][0][0], float(ordered[0]))
    high = max(float(np.nextafter(ordered[-1], np.inf)),
               max((b for values in epochs.values() for _, b in values), default=-np.inf))
    # Camera and LFP durations never determine the neural recording envelope.
    gaps = []
    lfp = source.get("processing/ecephys/LFP")
    lfp_bounds = []
    if lfp is not None:
        for _, series in lfp.groups():
            if "timestamps" in series and len(series["timestamps"]):
                a, b = float(series["timestamps"][0]), float(series["timestamps"][-1])
                if low - 1 <= a < b <= high + 1:
                    lfp_bounds.append([a, b])
    lfp_bounds.sort()
    for index in np.flatnonzero(np.diff(ordered) > 1.0):
        a, b = float(np.nextafter(ordered[index], np.inf)), float(ordered[index + 1])
        corroborated = any(abs(a - left[1]) < .05 and abs(b - right[0]) < .05
                           for left, right in zip(lfp_bounds[:-1], lfp_bounds[1:]))
        if not corroborated:
            raise ValueError(f"Unresolved population-wide spike gap: {a} to {b}")
        gaps.append([a, b])
    from src.data.intervals import subtract
    coverage = subtract([[low, high]], gaps)
    opto = source["stimulus/presentation/Opto Stim"]
    pulse_start, pulse_end = opto["start_time"][:], opto["stop_time"][:]
    if (not np.isfinite(pulse_start).all() or not np.isfinite(pulse_end).all()
            or np.any(pulse_end <= pulse_start) or np.any(np.diff(pulse_start) < 0)):
        raise ValueError("Invalid optotagging train times")
    corrections = []
    if "optotagging" not in epochs:
        if not len(pulse_start) or pulse_end.max() > high:
            raise ValueError("Cannot establish optotagging bounds")
        epochs["optotagging"] = [[float(pulse_start.min()), high]]
        corrections.append(dict(field="optotagging_epoch", original=[e for e in original if e["tag"] == "optotagging"],
                                replacement=epochs["optotagging"], reason="reversed source bounds; observed stimulation onset and neural coverage end"))
    epochs = {k: intersect(merge(v), coverage).tolist() for k, v in epochs.items()}
    for start, end in zip(pulse_start, pulse_end):
        if not any(a <= start < end <= b for a, b in epochs["optotagging"]):
            raise ValueError("Optotagging train outside neural coverage/epoch")
    baseline_start = epochs["baseline"][0][0]
    return dict(item, clock=dict(origin_s=baseline_start, duration_s=high-baseline_start,
                                 clock_method="source_neural_epochs_and_observed_spikes", clock_scale=1.0),
                session_offset_s=0.0, placement_method="source_session_clock",
                recording_intervals=coverage.tolist(), epoch_intervals=epochs,
                acquisition_gaps=gaps, gap_boundary_method="observed spike boundaries corroborated by separate LFP segments",
                timing_corrections=corrections)
