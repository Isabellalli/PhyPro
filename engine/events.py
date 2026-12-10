"""One-to-one crash matching to observed alarm onsets within 15 minutes."""
import numpy as np

EVENT_VERSION = 'crash-alarm-onset-L0-H15m-v2'
EVENT_HORIZON_SECONDS = 900.0


def event_policy():
    return dict(version=EVENT_VERSION, event_type='crash',
        lead_seconds=0.0, horizon_seconds=EVENT_HORIZON_SECONDS, interval='[event,event+900s]',
        coverage='full_same_day_contiguous_evaluation_grid',
        alarm='score >= saved_threshold; no smoothing or recalibration',
        alarm_onset='observed 0-to-1 transition between contiguous same-day samples',
        active_at_event='earlier ongoing alarms do not count; a new onset is required',
        left_censored_alarm='initial 1 at a day/segment boundary is not an observed onset',
        cooldown='window unknown labels do not suppress event matches',
        matching='chronological crashes, earliest unused onset; one alarm per crash and one crash per alarm',
        delay='minutes; mean over detected covered events only; misses remain missing',
        false_alarms='contiguous false-positive fragments / known-normal observation hours',
        normal_alarm_fraction='alarmed known-normal samples / all known-normal samples; equals window FPR on the regular grid')


def event_metrics(predictions, bundle, labels=None, horizon_seconds=EVENT_HORIZON_SECONDS):
    pred = np.asarray(predictions, dtype=bool)
    times, days = np.asarray(bundle.times, dtype=float), np.asarray(bundle.days)
    labels = np.asarray(bundle.window if labels is None else labels)
    cadence = float(bundle.cadence)
    if not (pred.shape == times.shape == days.shape == labels.shape) or times.ndim != 1:
        raise ValueError('Timestamp/prediction/label shape mismatch')
    if (not np.isfinite(times).all() or not np.isfinite(cadence) or cadence <= 0
            or not np.isfinite(horizon_seconds) or horizon_seconds <= 0
            or not np.isin(labels, [-1, 0, 1]).all()):
        raise ValueError('Invalid timestamps, cadence, horizon or labels')
    if len(times) > 1 and np.any(np.diff(times) <= 0):
        raise ValueError('Event evaluation timestamps must be strictly increasing')
    event_times, event_days = np.asarray(bundle.event_times, dtype=float), np.asarray(bundle.event_days)
    if event_times.ndim != 1 or event_times.shape != event_days.shape or not np.isfinite(event_times).all():
        raise ValueError('Invalid crash event annotations')
    linked = np.zeros(len(times), dtype=bool)
    linked[1:] = (days[1:] == days[:-1]) & (np.diff(times) <= 1.5*cadence)
    normal = labels == 0
    false = pred & normal
    previous_false = np.zeros(len(times), dtype=bool)
    previous_false[1:] = false[:-1]
    false_count = int(np.sum(false & ~(previous_false & linked)))
    normal_hours = float(normal.sum()*cadence/3600)
    previous_pred = np.zeros(len(times), dtype=bool)
    previous_pred[1:] = pred[:-1]
    episode_starts = pred & ~(previous_pred & linked)
    last_alarm_start = np.maximum.accumulate(np.where(episode_starts, np.arange(len(times)), -1))
    # A segment starting at 1 has an unknown earlier onset. Only a directly
    # observed 0 -> 1 transition can be matched to a crash (L = 0).
    alarm_starts = pred & ~previous_pred & linked
    available_starts = set(np.flatnonzero(alarm_starts).tolist())
    # A score is held until the next sample within a contiguous segment. Full
    # coverage requires observing the event and the entire post-event horizon.
    segments = np.cumsum(~linked)-1
    segment_ends = np.flatnonzero(np.r_[~linked[1:], True]) if len(times) else np.array([], dtype=int)
    rows, delays, covered, active_count = [], [], 0, 0
    for event_index in np.argsort(event_times, kind='stable'):
        t, day = event_times[event_index], event_days[event_index]
        end = t+float(horizon_seconds)
        at = int(np.searchsorted(times, t, side='right'))-1
        valid = (at >= 0 and days[at] == day and t-times[at] <= 1.5*cadence)
        if valid:
            segment_end = segment_ends[segments[at]]
            valid = times[segment_end] >= end
        row = dict(unix_time=float(t), day=int(day), horizon_end=float(end),
            covered=bool(valid), detected=None, active_at_event=None,
            first_detection_time=None, alarm_start_time=None, alarm_start_left_censored=None,
            matched_alarm_id=None, active_alarm_start_time=None,
            active_alarm_start_left_censored=None,
            delay_minutes=float('nan'))
        if not valid:
            row['exclusion_reason'] = 'insufficient_same_day_contiguous_horizon_coverage'
            rows.append(row)
            continue
        covered += 1
        active = bool(pred[at])
        active_count += active
        if active:
            start_index = last_alarm_start[at]
            row.update(active_alarm_start_time=float(times[start_index]),
                       active_alarm_start_left_censored=bool(not linked[start_index]))
        candidates = np.flatnonzero(alarm_starts & (days == day) & (times >= t) & (times <= end))
        # Deliberately includes onsets at labels == -1. Labels never decide
        # whether an accident is detected; only timing and onset allocation do.
        hit_index = next((int(i) for i in candidates if int(i) in available_starts), None)
        found = hit_index is not None
        first = float(times[hit_index]) if found else None
        delay = (first-t)/60 if found else float('nan')
        row.update(detected=found, active_at_event=active,
                   first_detection_time=first, delay_minutes=delay)
        if found:
            available_starts.remove(hit_index)
            row.update(alarm_start_time=first, alarm_start_left_censored=False,
                       matched_alarm_id=hit_index)
        else:
            row['miss_reason'] = ('eligible_onsets_already_matched' if len(candidates)
                                  else 'no_observed_0_to_1_onset_in_horizon')
        rows.append(row)
        if found:
            delays.append(delay)
    detected_count = len(delays)
    recall = detected_count/covered if covered else float('nan')
    return dict(event_metric_version=EVENT_VERSION, event_lead_seconds=0.0,
        event_horizon_seconds=float(horizon_seconds),
        total_event_count=len(event_times), event_count=covered,
        uncovered_events=len(event_times)-covered, detected_event_count=detected_count,
        active_at_event_count=active_count, event_recall=recall,
        detection_delay_minutes=float(np.mean(delays)) if delays else float('nan'),
        detection_delay_std_minutes=float(np.std(delays)) if delays else float('nan'),
        detection_delay_median_minutes=float(np.median(delays)) if delays else float('nan'),
        miss_percent=100*(1-recall) if covered else float('nan'),
        false_alarm_count=false_count, normal_hours=normal_hours,
        false_alarms_per_hour=false_count/normal_hours if normal_hours else float('nan'),
        normal_alarm_fraction=float(false.sum()/normal.sum()) if normal.any() else float('nan'),
        events=rows)
