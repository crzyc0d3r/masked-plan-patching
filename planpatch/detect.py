"""Conservative attribution of the first visible failure to its producer."""


def diagnose(plan, world, trace):
    if not trace.records:
        return []
    failed = trace.records[-1]
    op = failed.action
    if failed.failure == "wrong_station":
        ride = world.routes.get(op.arg) if op.kind == "ride" else None
        event = world.calendar.get(op.arg) if op.kind == "attend" else None
        required = ride.origin if ride else event.station if event else None
        if not required or required == failed.before.station:
            return []
        causes = (s for s in reversed(trace.records[:-1])
                  if s.before.station != s.after.station)
    elif failed.failure in ("missed_departure", "missed_window", "past_wait"):
        deadline = {"ride": lambda: world.routes[op.arg].depart,
                    "attend": lambda: world.calendar[op.arg].closes,
                    "wait": lambda: op.arg}[op.kind]()
        causes = (s for s in reversed(trace.records[:-1])
                  if s.before.time <= deadline < s.after.time)
    elif failed.failure == "observation_mismatch":
        causes = iter([failed])
    else:
        return []
    culprit = next(causes, None)
    if culprit is None or plan.nodes[culprit.step].fixed:
        return []
    selected = [culprit.step]
    # The only structured intent label is "via <route>". Free text stays opaque.
    node = plan.nodes[culprit.step]
    if culprit.action.kind == "ride":
        while node.parent:
            node = plan.nodes[node.parent]
            if node.intent == "via " + culprit.action.arg:
                selected.append(node.name + ".intent")
    return selected
