"""Publication metrics from synchronized simulation results and control records."""
from collections import Counter
import math

CONTACT_XY, CONTACT_Z, RELEASE_CM, RELEASE_STEPS = 75., 120., 10., 3
WIN_S = 0.3
GUARD_STATES = ('PASS', 'RESELECT', 'DWA', 'HOLD')
WAIT_CATEGORIES = ('Plan', 'Yield', 'Look', 'Recov.')


def contact_onsets(rows):
    """Classify each pedestrian contact once at onset."""
    t, rob, peds = [], [], []
    for r in rows:
        p = r.get('robot_pose')
        if not p:
            continue
        t.append(float(r.get('sim_time_s') or 0.))
        rob.append(p)
        peds.append([(a.get('id'), a.get('pose'), a.get('velocity_per_step'))
                     for a in (r.get('nearby_agents') or [])
                     if a.get('type') == 'human' and a.get('pose')
                     and not (a.get('present') is False and a.get('activity_command_acknowledged') is True)])
    n = len(t)

    def back(i):                      # earliest index inside the 0.3 s window ending at i
        j = i
        while j > 0 and t[i]-t[j-1] <= WIN_S+1e-6:
            j -= 1
        return j

    def still(i):
        if i == 0:
            return None
        j = back(i)
        if j == i:
            j = i-1
        moved = math.hypot(rob[i][0]-rob[j][0], rob[i][1]-rob[j][1])
        step = math.hypot(rob[i][0]-rob[i-1][0], rob[i][1]-rob[i-1][1])
        return moved < 3. and step < 1.

    hist, track, events = {}, {}, []
    for i in range(n):
        rp = rob[i]
        seen = set()
        for pid, hp, vps in peds[i]:
            hist.setdefault(pid, []).append((i, hp))
            seen.add(pid)
            if abs(hp[2]-rp[2]) > CONTACT_Z:
                continue
            d = math.hypot(hp[0]-rp[0], hp[1]-rp[1])
            st = track.setdefault(pid, dict(on=False, rel=0))
            if d <= CONTACT_XY:
                st['rel'] = 0
                if st['on']:
                    continue
                st['on'] = True
                events.append(dict(t=round(t[i], 2), cls=classify(i, pid, hp, vps, d, t, rob, hist, back, still)))
            elif st['on']:
                if d > CONTACT_XY+RELEASE_CM:
                    st['rel'] += 1
                    if st['rel'] >= RELEASE_STEPS:
                        st.update(on=False, rel=0)
                else:
                    st['rel'] = 0
        for pid, st in track.items():
            if pid not in seen and st['on']:
                st['rel'] += 1
                if st['rel'] >= RELEASE_STEPS:
                    st.update(on=False, rel=0)

    return events


def classify(i, pid, hp, vps, d, t, rob, hist, back, still):
    rp = rob[i]
    j = back(i)
    if j == i:
        return 'active_no_history'
    if still(i):
        return 'passive_stationary'
    dt = t[i]-t[j]
    vr = ((rp[0]-rob[j][0])/dt, (rp[1]-rob[j][1])/dt)
    ph = [(k, p) for k, p in hist[pid] if k >= j]
    if len(ph) >= 2 and t[ph[-1][0]] > t[ph[0][0]]:
        dth = t[ph[-1][0]]-t[ph[0][0]]
        vh = ((ph[-1][1][0]-ph[0][1][0])/dth, (ph[-1][1][1]-ph[0][1][1])/dth)
    elif vps and i > 0 and t[i] > t[i-1]:
        vh = (vps[0]/(t[i]-t[i-1]), vps[1]/(t[i]-t[i-1]))
    else:
        return 'active_no_history'
    ux, uy = (hp[0]-rp[0])/max(d, 1e-6), (hp[1]-rp[1])/max(d, 1e-6)
    yaw = math.radians(rp[4])
    rear = ux*math.cos(yaw)+uy*math.sin(yaw) < 0
    if rear and -(vh[0]*ux+vh[1]*uy) > vr[0]*ux+vr[1]*uy:
        return 'passive_rear'
    return 'active'


def publication_metrics(row, steps, control_ticks=()):
    """Use the publication's arrival, onset attribution and wait denominators."""
    expected_contacts = int(row['HCR_event_count'] or 0) if int(row['ped_count']) else 0
    counts = Counter(event['cls'] for event in contact_onsets(steps)) if int(row['ped_count']) else Counter()
    active = counts['active'] + counts['active_no_history']
    reached = row['task_completed'] in (True, 1, 'true', 'True', '1')
    strict_success = reached and expected_contacts == 0
    compliant = row['raw_DCR']
    matching = sum(counts.values()) == expected_contacts
    safe = reached and active == 0 if matching else None
    idle = Counter()
    guard = Counter()
    total = 0
    for tick in control_ticks:
        total += 1
        state = tick.get('guard_state')
        if state in GUARD_STATES:
            guard[state] += 1
        reason, primitive = tick.get('hold_reason'), tick.get('primitive')
        if reason == 'guard' or primitive == 'wait':
            idle['Yield'] += 1
        elif primitive == 'turn':
            idle['Look'] += 1
        elif reason == 'failure':
            idle['Recov.'] += 1
        elif reason in ('start','no_plan'):
            idle['Plan'] += 1
    specific = {name:idle[name]/total for name in WAIT_CATEGORIES} if total else None
    return {'SR': reached, 'SafeSR':safe, 'Strict-SafeSR':strict_success,
            'SPL':row['SPL'], 'RC':row['RC'], 'DCR':compliant,
            'RAC-SR@80': None if safe is None else bool(safe and compliant is not None and float(compliant)>=.8),
            'Ped.':expected_contacts if int(row['ped_count']) else None,
            'Wait':sum(idle.values())/total if total else None,'wait_breakdown':specific,'control_ticks':total,
            'contact_onsets_match':matching,'active_contacts':active,'stationary_contacts':counts['passive_stationary'],
            'rear_contacts':counts['passive_rear'],'guard':dict(guard)}
