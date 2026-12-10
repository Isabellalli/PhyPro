"""Window and event metrics for the two benchmark protocols."""

import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve

from .ranking import ranking_metrics as _window_ranking_metrics
from .events import event_metrics as _event_metrics, event_policy, EVENT_HORIZON_SECONDS

def window_scores(scores):
    values = np.asarray(scores, dtype=float)
    if values.ndim not in (1, 2) or not len(values):
        raise ValueError('Scores must be nonempty [windows] or [windows,nodes]')
    if values.ndim == 2 and values.shape[1] == 0:
        raise ValueError('Scores have no nodes')
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite anomaly score; refusing to report/select a threshold')
    return values.mean(axis=1) if values.ndim == 2 else values.copy()


def aggregate_labels(labels):
    values = np.asarray(labels)
    if not np.isin(values, [-1, 0, 1]).all():
        raise ValueError('Labels must be -1, 0 or 1')
    if values.ndim == 1:
        return values.astype(int)
    if values.ndim != 2:
        raise ValueError('Labels must be [windows] or [windows,nodes]')
    # A positive node takes priority over unknown nodes in the same window.
    return np.where((values == 1).any(axis=1), 1,
                    np.where((values == -1).any(axis=1), -1, 0))




def _aligned(scores, labels):
    scores = window_scores(scores)
    labels = aggregate_labels(labels)
    if scores.shape != labels.shape:
        raise ValueError('Score/label shape mismatch: {} vs {}'.format(scores.shape, labels.shape))
    return scores, labels


def label_distribution(labels):
    """Count ground-truth windows once, with unknowns excluded from prevalence."""
    labels = aggregate_labels(labels)
    total = int(labels.size)
    positive = int((labels == 1).sum())
    normal = int((labels == 0).sum())
    unknown = int((labels == -1).sum())
    known = positive + normal
    return dict(total_windows=total, positive_windows=positive, normal_windows=normal,
                unknown_windows=unknown, known_windows=known,
                anomaly_ratio_known=positive / known if known else float('nan'),
                anomaly_ratio_all=positive / total if total else float('nan'))




def binary_metrics(prediction, labels):
    pred = np.asarray(prediction, dtype=bool)
    labels = aggregate_labels(labels)
    if pred.shape != labels.shape:
        raise ValueError('Prediction/label shape mismatch')
    known = labels != -1
    if not known.any():
        raise ValueError('No known labels to evaluate')
    y, p = labels[known], pred[known]
    tp = int(np.sum(p & (y == 1))); fp = int(np.sum(p & (y == 0)))
    fn = int(np.sum(~p & (y == 1))); tn = int(np.sum(~p & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return dict(precision=precision, recall=recall,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0,
                window_fpr=fp/(fp+tn) if fp+tn else float('nan'),
                tp=tp, fp=fp, fn=fn, tn=tn, known_windows=int(known.sum()),
                unknown_windows=int((~known).sum()))


def ranking_metrics(scores, labels):
    scores, labels = _aligned(scores, labels)
    return _window_ranking_metrics(scores, labels)


def best_f1_threshold(scores, labels):
    """Exact >= threshold search, group tied scores, highest threshold wins ties."""
    scores, labels = _aligned(scores, labels)
    known = labels != -1
    s, y = scores[known], labels[known]
    if np.unique(y).size != 2:
        raise ValueError('Validation needs both normal and anomaly windows')
    order = np.argsort(-s, kind='stable'); s, y = s[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y == 1)[ends]; fp = ends + 1 - tp; fn = int((y == 1).sum()) - tp
    f1 = 2 * tp / (2 * tp + fp + fn)
    index = int(np.argmax(f1))
    threshold = float(s[ends[index]])
    result = binary_metrics(scores >= threshold, labels)
    return threshold, result




def event_metrics(predictions, bundle, labels=None, horizon_seconds=EVENT_HORIZON_SECONDS):
    labels = bundle.window if labels is None else aggregate_labels(labels)
    return _event_metrics(predictions, bundle, labels, horizon_seconds=horizon_seconds)




def daily_metrics(scores, bundle, threshold):
    # Freeze the pooled operating threshold; never recalibrate it using a test day.
    from dataclasses import replace
    result = {}
    for day in sorted(np.unique(bundle.days)):
        mask = bundle.days == day
        events = bundle.event_days == day
        daily = replace(bundle, window=bundle.window[mask], nodes=bundle.nodes[mask],
            times=bundle.times[mask], days=bundle.days[mask], clean=bundle.clean[mask],
            event_times=bundle.event_times[events], event_days=bundle.event_days[events])
        predictions = scores[mask] >= threshold
        row = (binary_metrics(predictions, daily.window) if np.any(daily.window != -1) else
               dict(precision=float('nan'), recall=float('nan'), f1=float('nan'),
                    window_fpr=float('nan'), tp=0, fp=0, fn=0, tn=0))
        row.update(label_distribution(daily.window))
        row.update(ranking_metrics(scores[mask], daily.window))
        row.update(event_metrics(predictions, daily))
        result[str(int(day))] = row
    return result


def _json_value(value):
    if isinstance(value, dict): return {k:_json_value(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [_json_value(v) for v in value]
    if isinstance(value, np.ndarray): return _json_value(value.tolist())
    if isinstance(value, np.generic): return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    if value is None or isinstance(value, (str,int,bool,float)): return value
    return str(value)



def _calibrate(scores, labels, days, validation_days):
    rows = []
    for day in validation_days:
        mask = days == day
        if not mask.any():
            raise ValueError(f"Validation day {day} is missing")
        threshold, metrics = best_f1_threshold(scores[mask], labels[mask])
        rows.append(dict(day=int(day), threshold=threshold, f1=metrics["f1"],
                         quantile=float(np.mean(scores[mask] <= threshold))))
    pooled, _ = best_f1_threshold(scores, labels)
    return dict(rule="validation_f1", validation_days=list(validation_days), daily=rows,
                quantile=float(np.median([row["quantile"] for row in rows])),
                validation_threshold=pooled, comparison=">=", score_direction="higher_is_anomalous")


def _fpr_diagnostics(validation_scores, validation_bundle, scores, bundle, validation_days):
    normal = validation_scores[validation_bundle.window == 0]
    for day in validation_days:
        if not np.any((validation_bundle.days == day) & (validation_bundle.window == 0)):
            raise ValueError("No validation normal windows for FPR calibration")
    rows = []
    for target in (.01, .025, .05, .1, .2):
        threshold = float(np.quantile(normal, 1 - target))
        prediction = scores >= threshold
        metrics = binary_metrics(prediction, bundle.window)
        events = event_metrics(prediction, bundle)
        rows.append(dict(target_validation_fpr=target, threshold=threshold,
                         window_fpr=metrics["window_fpr"], event_recall=events["event_recall"],
                         detection_delay_minutes=events["detection_delay_minutes"],
                         detection_delay_std_minutes=events["detection_delay_std_minutes"],
                         miss_percent=events["miss_percent"]))
    return rows


def ft_aed_report(validation_scores, validation_bundle, scores, bundle, *, model_id,
                  score_name, split, output, grids, training=None, clean_mse=None, constant=None):
    validation, _ = _aligned(validation_scores, validation_bundle.window)
    test, _ = _aligned(scores, bundle.window)
    validation_days = split["validation_days"]
    if constant is None:
        calibration = _calibrate(validation, validation_bundle.window, validation_bundle.days, validation_days)
        threshold = calibration["validation_threshold"]
        threshold_source = "validation_only"
        diagnostics = _fpr_diagnostics(validation, validation_bundle, test, bundle, validation_days)
    else:
        if not np.all(validation == constant) or not np.all(test == constant):
            raise ValueError("Constant scores must equal the fixed prediction")
        calibration = dict(rule="fixed_prediction", prediction=constant, validation_days=list(validation_days),
                           daily=[], quantile=None, validation_threshold=None, comparison=">=",
                           score_direction="higher_is_anomalous")
        threshold, threshold_source, diagnostics = .5, "predefined_constant_prediction", []

    predictions = test >= threshold
    metrics = binary_metrics(predictions, bundle.window)
    metrics.update(label_distribution(bundle.window))
    metrics.update(ranking_metrics(test, bundle.window))
    metrics.update(event_metrics(predictions, bundle))
    result = dict(evaluation_version="event-labels-window-mean-v4", model=model_id, score_name=score_name,
                  validation_days=list(validation_days), test_days=list(split["test_days"]),
                  context=dict(training_protocol=training or {}),
                  label_policy=dict(human_before=0, human_after=1800, crash_before=900,
                                    crash_after=1800, cooldown_start=1800, cooldown_end=6300,
                                    cooldown_overrides_positive=True),
                  aggregation="node_mean/window_OR_positive_first", calibration=calibration,
                  threshold=threshold, metrics=metrics, clean_reconstruction_mse=clean_mse,
                  mse_definition="weighted_squared_error_current_frame_last_3_normalized_features",
                  threshold_source=threshold_source, event_evaluation=event_policy(),
                  fpr_diagnostics=diagnostics, evaluation_grid=grids,
                  ranking_definitions=dict(ap="sklearn.average_precision_score",
                                           pr_auc="alias_of_ap", pr_auc_trapezoid="auc(recall, precision)"),
                  per_day_metrics=daily_metrics(test, bundle, threshold))
    np.savez_compressed(output / "scores.npz", scores=np.asarray(scores), window_labels=bundle.window,
                        node_labels=bundle.nodes, unix_time=bundle.times, day=bundle.days, predictions=predictions,
                        validation_scores=np.asarray(validation_scores), validation_window_labels=validation_bundle.window,
                        validation_day=validation_bundle.days, validation_unix_time=validation_bundle.times,
                        threshold=threshold, event_times=bundle.event_times, event_days=bundle.event_days,
                        cadence=bundle.cadence, metadata=json.dumps(_json_value(result), allow_nan=False))
    return result


def corridor_window_metrics(data, node_scores, constant=None):
    from sklearn.metrics import auc, confusion_matrix, f1_score, precision_score, recall_score

    test = data["splits"] == "test"
    labels = data["labels"][test]
    if constant is None:
        scores = node_scores[test].mean(axis=1)
        if not np.isfinite(scores).all() or set(labels.tolist()) != {0, 1}:
            raise ValueError("Corridor window metrics require finite scores and both label classes")
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
        threshold = float(thresholds[int(np.argmax(f1))])
        predictions = scores >= threshold
        rule = "F1_max(test): threshold selected using test labels; oracle metric"
        pr_auc = float(auc(recall[::-1], precision[::-1]))
    else:
        scores = np.full(labels.shape, float(constant))
        threshold = None
        predictions = np.full(labels.shape, bool(constant))
        rule = "fixed all-anomaly" if constant else "fixed all-normal"
        pr_auc = float(average_precision_score(labels, scores)) if len(np.unique(labels)) == 2 else None

    tn, fp, fn, tp = map(int, confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    both_classes = len(np.unique(labels)) == 2
    return dict(threshold_rule=rule, threshold=threshold, f1=float(f1_score(labels, predictions, zero_division=0)),
                precision=float(precision_score(labels, predictions, zero_division=0)),
                recall=float(recall_score(labels, predictions, zero_division=0)),
                roc_auc=float(roc_auc_score(labels, scores)) if both_classes else None,
                ap=float(average_precision_score(labels, scores)) if both_classes else None,
                pr_auc=pr_auc, specificity=tn / max(tn + fp, 1), fpr=fp / max(tn + fp, 1),
                tn=tn, fp=fp, fn=fn, tp=tp, normal_windows=int((labels == 0).sum()),
                accident_windows=int((labels == 1).sum()))


def corridor_event_metrics(data, node_scores, eligible_events):
    if eligible_events is None:
        return {}
    scores = np.asarray(node_scores, dtype=float)
    if scores.ndim == 2:
        scores = scores.mean(axis=1)
    test = data["splits"] == "test"
    values = scores[test]
    labels = data["labels"][test]
    candidates = np.unique(values)
    best, best_f1 = float(candidates[0]), -1.
    for threshold in candidates:
        predicted = values >= threshold
        tp = np.sum((labels == 1) & predicted)
        fp = np.sum((labels == 0) & predicted)
        fn = np.sum((labels == 1) & ~predicted)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1 or (f1 == best_f1 and threshold > best):
            best, best_f1 = float(threshold), float(f1)
    alarms = scores >= best
    delays = [float(np.flatnonzero(alarms[ids])[0]) * .5 for ids in eligible_events if alarms[ids].any()]
    return dict(event_recall=len(delays) / len(eligible_events) if eligible_events else None,
                delay=float(np.mean(delays)) if delays else None, eligible_events=len(eligible_events),
                detected_events=len(delays), threshold=best, threshold_rule="F1_max(test)")
