def trigger(enabled=True):
    events = [dict(op="grid_trigger")] if enabled else []
    return dict(__events=len(events), __event_values=events)


def wait(complete, enabled=True):
    if enabled and not complete:
        return dict(error="prerequisite grids are incomplete; concurrent grid execution is unsupported")
    events = [dict(op="grid_wait")] if enabled else []
    return dict(__events=len(events), __event_values=events)
