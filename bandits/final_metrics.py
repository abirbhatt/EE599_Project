"""Online alarm metrics, kept separate from retrospective estimate recovery."""
import numpy as np


def alarm_metrics(alarms, actions, env, followup=5000):
    """Score emitted alarm events against the known schedule after a run.

    The online policy never sees the schedule. False-alarm exposure counts pulls
    to unchanged arms over the run and pulls to changing arms before first change.
    """
    events = []
    alarm_by_arm = {arm: sorted(a.alarm_round for a in alarms if a.arm == arm)
                    for arm in range(env.means.shape[1])}
    for i, cp in enumerate(env.change_times):
        end = min(cp + followup, env.change_times[i + 1]
                  if i + 1 < len(env.change_times) else len(actions))
        for arm in np.flatnonzero(env.changed):
            valid = [t for t in alarm_by_arm[arm] if cp <= t < end]
            events.append(dict(arm=int(arm), change_round=int(cp),
                               alarm_round=int(valid[0]) if valid else None,
                               delay=int(valid[0] - cp) if valid else None,
                               missed=not bool(valid), censor_limit=int(end - cp),
                               pre_change_gap=float(np.max(env.means[cp - 1]) -
                                                    env.means[cp - 1, arm]),
                               was_pre_change_best=bool(arm == np.argmax(env.means[cp - 1]))))
    first_change = int(env.change_times[0]) if len(env.change_times) else len(actions)
    actions = np.asarray(actions)
    stable_exposure = int(np.sum(~env.changed[actions]))
    pre_change_exposure = int(np.sum(env.changed[actions[:first_change]]))
    stable_alarms = sum(not env.changed[a.arm] for a in alarms)
    pre_change_alarms = sum(env.changed[a.arm] and a.alarm_round < first_change for a in alarms)
    return dict(events=events,
                stable_false_alarms=int(stable_alarms),
                stable_exposure=stable_exposure,
                stable_false_per_1000=1000 * stable_alarms / stable_exposure
                if stable_exposure else None,
                pre_change_false_alarms=int(pre_change_alarms),
                pre_change_exposure=pre_change_exposure,
                pre_change_false_per_1000=1000 * pre_change_alarms / pre_change_exposure
                if pre_change_exposure else None,
                event_miss_fraction=float(np.mean([e['missed'] for e in events]))
                if events else None)
