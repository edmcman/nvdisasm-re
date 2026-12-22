def trigger(enabled=True):
    events = [dict(op="grid_trigger")] if enabled else []
    return dict(__events=len(events), __event_values=events)


def wait(complete, enabled=True):
    if enabled and not complete:
        return dict(error="prerequisite grids are incomplete; concurrent grid execution is unsupported")
    events = [dict(op="grid_wait")] if enabled else []
    return dict(__events=len(events), __event_values=events)


def dependent_start(events, programmatic=True):
    """Earliest producer progress (0 none, 1 prepared, 2 finished) at which a dependent grid may start.
    `events` gives, per block, the progress at its first enabled trigger, or at its completion without one."""
    return max(events) if programmatic else 2
