"""Front-camera guard against people: no learned planner, no fitted parameter and no simulator truth.

People come from two sources in the front view: a frozen person detector (any posture, from the
first frame) whose boxes are placed with the metric depth inside them, and upright depth surfaces
that move in the world frame. Both are tracked in the odometry frame every control tick with the real
time step; position and velocity uncertainty widen each person's envelope over the prediction.
Robot and people are judged on one time grid that includes the robot's acceleration from its current
speed and the braking tail after the horizon. A person outside the 0.85 m margin may not be met inside
it; a person inside the margin may not be brought within the 0.75 m contact distance; a person already
in contact only allows paths that do not close in.
FLUX's own trajectory runs while it is clear of people for 3.5 s and its next 0.3 s and braking tail are clear
of upright surfaces. Otherwise every substitute must first be executable for 1 s and brake to rest; then
FLUX's own candidates in FLUX's score order, a gentle full-speed arc, FLUX's own path while clear for
2 s, and finally FLUX's candidates slower and arcs up to the 1 rad/s turn rate are tried, behind a
crossing person and on the side already taken. Backing up is off by default. The robot stops only
when every path is blocked.
"""
import math
from collections import deque

import numpy as np

CONTACT_M = .50            # scored contact is 0.75 m between centres; depth sees the body surface ~0.25 m nearer
DETECT_S = .2              # two consecutive depth frames
ACTUATE_S = .1             # one public step
DECEL_M_S2 = 1.            # shared controller acceleration limit
Z_BAND_M = (.25, 1.6)      # above the floor under the robot
MIN_UPRIGHT_M = .40        # upright extent within one range slice (a stair riser is ~0.2 m)
CELL_M = .125
MIN_POINTS = 6
REARM_FRAMES = 3
REACH_M = 2.5             # look-ahead for choosing a detour; stopping uses guard_distance
MIN_DETOUR_M = .3
MOVING_LAG = 5            # compare with the frame 0.5 s earlier
MIN_MOVING_M_S = .25
MOVING_FRAMES = 5         # consecutive frames of consistent motion; viewpoint changes flicker
EDGE_BEARING_DEG = 40.    # clusters cut by the view or range limits shift without moving
CLUSTER_M = .3
MAX_BODY_M = 1.2          # a moving cluster is body-sized; a wall revealed behind a corner is not
MAX_OBSTACLE_M_S = 2.
PREDICT_S = 2.
TRACK_M = 5.              # tracking range: a walker closing at 2 m/s is confirmed ~3.4 m out
V_REF_M_S = 1.            # the shared tracker's reference speed
BODY_M = .2               # visible body surface to body centre
TORSO = (.3, .8)          # box height fraction read for depth
SIGMA_MAX_M = .5          # largest uncertainty added to the contact envelope
DROP_SIGMA_M = 1.         # a track this uncertain is no longer protected
ACCEL_NOISE = 2.          # m/s^2, constant-velocity process noise
PERSON_REACH_M = .85      # visible person: scored contact at 0.75 m between centres plus 0.1 m
HARD_M = .75              # scored contact distance between centres: never entered by the robot's own motion
ESCAPE_TOL_M = .02        # a person already inside the margin may not get closer than this
MISSED_S = 1.             # a track undetected this long is released; its uncertainty grows meanwhile
BEHIND_M = -.15           # a person this far behind the robot and moving away is released
MOTION_MIN_M = 1.2        # depth-motion fallback only beyond this range (near walls flicker)
CROSSING_M_S = .3         # lateral speed above which a person is passed behind
ROBOT_RADIUS_M = .36      # Go2 footprint for the static depth check of substitute paths
ARC_RATES_RPS = np.linspace(-1., 1., 11)   # the shared controller's angular speed limit is 1 rad/s
ARC_SPEEDS_M_S = (1., .5)                   # 0.5 m/s at 1 rad/s turns on a 0.5 m radius
REVERSE_M_S, REVERSE_RATES_RPS, REVERSE_S = -.5, (-.6, 0., .6), 1.   # only when no forward path is usable and a person closes in
HOLD_OPEN_M = .2          # leaving a stop needs a path that opens the gap to a near person by this much
FLUX_SPEEDS = (1., .6)    # FLUX candidates are also tried slower
HORIZON_S = 2.            # a conflict this soon may take the fallback paths
EARLY_S = 3.5             # a conflict this soon is answered with another FLUX candidate at full speed
GENTLE_RATES_RPS = np.linspace(-.5, .5, 11)   # full-speed arcs for an early conflict no FLUX candidate avoids
SHORT_S = 1.              # every substitute must be executable this long, then brake to rest
NATIVE_SHORT_S = .3       # FLUX's own path: only its detection-to-actuation time and braking tail against upright surfaces
NATIVE_RADIUS_M = .2      # Go2 half width: the body itself, not the substitute paths' margin
BOX_DEPTH_M = .5          # upright cells inside a person box within this range of the person are the body
SCORE_RAD = 1.            # cost of FLUX's lowest-scored candidate relative to its best
ARC_RAD = 1.              # cost of leaving FLUX's candidates for a constant-curvature arc
REVERSE_ENABLED = False   # no rear view: backing up is off unless explicitly enabled
BEHIND_RAD = .3           # cost of passing in front of a crossing person
SIDE_RAD = .2             # cost of changing the side of a detour
SPEED_RAD = .1            # cost per m/s below the reference speed


def guard_distance(speed_m_s):
    v = max(0., float(speed_m_s))
    return CONTACT_M+v*(DETECT_S+ACTUATE_S)+v*v/(2*DECEL_M_S2)


def robot_points(depth_m, intrinsic, camera_to_robot, *, stride=4, max_range_m=6.):
    depth = np.asarray(depth_m, float).squeeze()[::stride, ::stride]
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
    k = np.asarray(intrinsic, float)
    ok = np.isfinite(depth) & (depth > .05) & (depth < max_range_m)
    z = depth[ok]
    cam = np.stack([(u[ok]*stride-k[0, 2])/k[0, 0]*z, (v[ok]*stride-k[1, 2])/k[1, 1]*z, z], 1)
    return cam @ camera_to_robot[:3, :3].T + camera_to_robot[:3, 3]


def upright_obstacles(points, half_height_m, *, reach_m=3.):
    """Robot-frame XY of surfaces that stand upright, extracted once per depth frame.

    A cell counts when its 2x2 neighbourhood (0.25 m) spans MIN_UPRIGHT_M in height;
    treads and kerbs spread the same rise over more range and stay below it.
    """
    height = points[:, 2]+half_height_m
    keep = ((points[:, 0] > .1) & (points[:, 0] < reach_m) & (np.abs(points[:, 1]) < reach_m) &
            (height > Z_BAND_M[0]) & (height < Z_BAND_M[1]))
    xy, height = points[keep, :2], height[keep]
    n = int(math.ceil(reach_m/CELL_M))
    if not len(xy):
        return np.empty((0, 2))
    ij = np.c_[np.floor(xy[:, 0]/CELL_M), np.floor(xy[:, 1]/CELL_M)+n].astype(int)
    low, high, count = np.full((n+1, 2*n+1), np.inf), np.full((n+1, 2*n+1), -np.inf), np.zeros((n+1, 2*n+1), int)
    at = (ij[:, 0], ij[:, 1])
    np.minimum.at(low, at, height)
    np.maximum.at(high, at, height)
    np.add.at(count, at, 1)
    mean = np.zeros(low.shape+(2,))
    np.add.at(mean, at, xy)
    upright = np.zeros(low.shape, bool)
    for a, b in ((0, 0), (-1, 0), (0, -1), (-1, -1)):      # the four 2x2 blocks holding a cell
        lo = np.minimum.reduce([np.roll(low, (-a-da, -b-db), (0, 1)) for da in (0, 1) for db in (0, 1)])
        hi = np.maximum.reduce([np.roll(high, (-a-da, -b-db), (0, 1)) for da in (0, 1) for db in (0, 1)])
        total = sum(np.roll(count, (-a-da, -b-db), (0, 1)) for da in (0, 1) for db in (0, 1))
        upright |= (hi-lo >= MIN_UPRIGHT_M) & (total >= MIN_POINTS)
    cells = np.argwhere(upright & (count >= 2))
    return mean[tuple(cells.T)]/count[tuple(cells.T)][:, None]


def arrival_s(distance, speed_m_s, target_m_s):
    """Time to cover `distance` from the current speed toward a target speed under the shared acceleration limit."""
    d, v0, vt = np.asarray(distance, float), max(0., float(speed_m_s)), max(1e-3, float(target_m_s))
    a = DECEL_M_S2
    ramp = abs(vt*vt-v0*v0)/(2*a)
    if v0 <= vt:
        inside = (np.sqrt(v0*v0+2*a*np.minimum(d, ramp))-v0)/a
    else:
        inside = (v0-np.sqrt(np.maximum(v0*v0-2*a*np.minimum(d, ramp), 0.)))/a
    return np.where(d <= ramp, inside, abs(vt-v0)/a+(d-ramp)/vt)


def free_arcs(paths, obstacles, reach_m, velocity=None, speed_m_s=0., radius=None, alpha=1.):
    """Distance each path can be driven before an obstacle comes within contact range, and its own length.

    `paths` is [K, T, >=2] in the robot frame. Paths are judged only over their own length.
    Each obstacle is checked where it will be when the robot, driving at `alpha` times the
    reference speed, gets to each point (its current place for the first). `radius` widens
    the envelope per obstacle."""
    paths = np.asarray(paths, float)[:, :, :2]
    paths = np.concatenate((np.zeros((len(paths), 1, 2)), paths), axis=1)
    seg = np.linalg.norm(np.diff(paths, axis=1), axis=2)
    arc = np.concatenate((np.zeros((len(paths), 1)), np.cumsum(seg, axis=1)), axis=1)
    grid = np.arange(0., reach_m+1e-9, .1)
    samples = np.stack([np.c_[np.interp(grid, a, p[:, 0]), np.interp(grid, a, p[:, 1])] for p, a in zip(paths, arc)])
    length = arc[:, -1]
    now = np.asarray(obstacles, float).reshape(-1, 2)
    if not len(now):
        return np.full(len(paths), np.inf), length
    velocity = np.zeros_like(now) if velocity is None else np.asarray(velocity, float).reshape(-1, 2)
    reach = CONTACT_M+(np.zeros(len(now)) if radius is None else np.asarray(radius, float).reshape(-1))
    lead = np.minimum(arrival_s(grid, speed_m_s, alpha*V_REF_M_S), PREDICT_S)
    ahead = now[None]+lead[:, None, None]*velocity[None]
    near = (((samples[:, :, None]-ahead[None])**2).sum(-1) < reach**2).any(-1)
    near &= grid[None] <= length[:, None]+1e-9
    return np.where(near.any(1), grid[near.argmax(1)], np.inf), length


def _clusters(xy):
    label = -np.ones(len(xy), int)
    for start in range(len(xy)):
        if label[start] >= 0:
            continue
        label[start], todo = start, [start]
        while todo:
            i = todo.pop()
            for j in np.flatnonzero((label < 0) & (np.linalg.norm(xy-xy[i], axis=1) < CLUSTER_M)):
                label[j] = start
                todo.append(j)
    return label


def _bodies(xy):
    label = _clusters(xy) if len(xy) else np.empty(0, int)
    parts = [xy[label == k] for k in np.unique(label)]
    return np.array([p.mean(0) for p in parts if np.ptp(p, axis=0).max() <= MAX_BODY_M]).reshape(-1, 2)


class MotionTracker:
    """Which obstacle cells belong to something moving, and how fast, from the robot's own odometry.

    Cells are placed in the world with the robot pose. A body-sized cluster whose centre has
    shifted from the nearest body-sized cluster 0.5 s earlier faster than MIN_MOVING_M_S is moving,
    with that velocity, once it has done so for MOVING_FRAMES frames in a consistent direction.
    Walls are longer than a body and stay static. A cluster cut by the edge of the view or of
    the depth range cannot start a track, but a confirmed track keeps its velocity there."""
    def __init__(self, dt_s=.1):
        self.dt_s = dt_s
        self.reset()

    def reset(self):
        self.history = deque(maxlen=MOVING_LAG)
        self.tracks = []          # (centre, velocity, frames) of clusters seen moving in the last frame

    def update(self, obstacles, pose, reach_m=TRACK_M):
        if pose is None:          # without odometry nothing can be called moving
            return np.zeros(len(obstacles), bool), np.zeros((len(obstacles), 2))
        local = np.asarray(obstacles, float).reshape(-1, 2)
        edge = ((local[:, 0] < .1+2*CELL_M) | (np.abs(local).max(1, initial=0.) > reach_m-2*CELL_M) |
                (np.degrees(np.abs(np.arctan2(local[:, 1], local[:, 0]))) > EDGE_BEARING_DEG))
        yaw = math.radians(float(pose[4]))
        c, s = math.cos(yaw), math.sin(yaw)
        to_world = np.array([[c, s], [s, -c]])      # (forward, left) -> world; this matrix is its own inverse
        world = local @ to_world.T+np.asarray(pose[:2], float)/100.
        moving, velocity = np.zeros(len(world), bool), np.zeros((len(world), 2))
        if len(self.history) == MOVING_LAG and len(world):
            centres = _bodies(self.history[0])
            dt = MOVING_LAG*self.dt_s
            label = _clusters(world)
            tracks = []
            for k in np.unique(label):
                member = label == k
                part = world[member]
                if np.ptp(part, axis=0).max() > MAX_BODY_M:
                    continue
                if edge[member].any():
                    known = [(c0+v0*self.dt_s, v0, n) for c0, v0, n in self.tracks
                             if n >= MOVING_FRAMES and np.linalg.norm(part.mean(0)-c0-v0*self.dt_s) <= CLUSTER_M]
                    if known:
                        tracks.append(known[0])
                        moving[member], velocity[member] = True, known[0][1]
                    continue
                if not len(centres):
                    continue
                shift = part.mean(0)-centres
                j = int(np.argmin(np.linalg.norm(shift, axis=1)))
                speed = float(np.linalg.norm(shift[j]))/dt
                if not MIN_MOVING_M_S <= speed <= MAX_OBSTACLE_M_S+CLUSTER_M/dt:
                    continue
                centre, v = part.mean(0), shift[j]/dt*min(1., MAX_OBSTACLE_M_S/speed)
                frames = 1+max((n for c0, v0, n in self.tracks
                                if np.linalg.norm(centre-c0-v0*self.dt_s) <= CLUSTER_M and v@v0 > .5*np.linalg.norm(v)*np.linalg.norm(v0)),
                               default=0)
                tracks.append((centre, v, frames))
                if frames >= MOVING_FRAMES:
                    moving[member] = True
                    velocity[member] = v
            self.tracks = tracks
            velocity = velocity @ to_world               # world -> (forward, left)
        else:
            self.tracks = []
        self.history.append(world)
        return moving, velocity


def clearances(points, half_height_m, limit_m=6.):
    """Measured free range in the left, centre and right thirds of the front view."""
    height = points[:, 2]+half_height_m
    keep = (points[:, 0] > .1) & (height > Z_BAND_M[0]) & (height < Z_BAND_M[1])
    xy = points[keep][:, :2]
    bearing = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
    ranges = np.linalg.norm(xy, axis=1)
    result = {}
    for name, low, high in (('left_clear_m', 15, 46), ('center_clear_m', -15, 15), ('right_clear_m', -46, -15)):
        r = ranges[(bearing >= low) & (bearing < high)]
        result[name] = round(float(np.percentile(r, 2)), 2) if len(r) >= MIN_POINTS else limit_m
    return result


def _to_world(pose):
    yaw = math.radians(float(pose[4]))
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s], [s, -c]]), np.asarray(pose[:2], float)/100.     # (forward, left) <-> world; self-inverse


class PersonTracker:
    """People seen by the detector, placed with the depth inside each box and filtered in the odometry frame.

    A track starts on the first detection, so a standing person is protected at once. A track
    missed by the detector is kept for MISSED_S seconds with growing uncertainty, unless the depth ray through its
    predicted place reaches clearly beyond it; it is also dropped behind the robot when moving
    away, beyond the tracking range, or when too uncertain."""
    def __init__(self, half_height_m, dt_s=.1):
        self.half_height_m, self.dt_s = half_height_m, dt_s
        self.reset()

    def reset(self):
        self.tracks, self.next_id, self.last, self.found = [], 0, [], []

    def _place(self, boxes, depth, intrinsic, mount):
        k = np.asarray(intrinsic, float)
        found = []
        for x1, y1, x2, y2, *conf in np.asarray(boxes, float).reshape(-1, 5):
            h, w = y2-y1, x2-x1
            r0, r1 = int(y1+TORSO[0]*h), int(y1+TORSO[1]*h)+1
            c0, c1 = int((x1+x2)/2-.2*w), int((x1+x2)/2+.2*w)+1
            patch = depth[max(r0, 0):r1, max(c0, 0):c1]
            patch = patch[np.isfinite(patch) & (patch > .05)]
            if len(patch) < 4:
                continue
            z = float(np.percentile(patch, 20))+BODY_M
            u, v = (x1+x2)/2, y1+.55*h
            cam = np.array([(u-k[0, 2])/k[0, 0]*z, (v-k[1, 2])/k[1, 1]*z, z])
            at = cam @ mount[:3, :3].T+mount[:3, 3]
            if np.hypot(*at[:2]) <= TRACK_M+1.:
                found.append((at[:2], float(conf[0]) if conf else 1., [float(x1), float(y1), float(x2), float(y2)]))
        return found

    def _cleared(self, local, depth, intrinsic, mount):
        """True when the depth ray through a predicted body reaches clearly beyond it."""
        p = np.array([local[0], local[1], 1.-self.half_height_m])
        cam = mount[:3, :3].T @ (p-mount[:3, 3])
        if cam[2] < .3:
            return False
        k = np.asarray(intrinsic, float)
        u, v = k[0, 0]*cam[0]/cam[2]+k[0, 2], k[1, 1]*cam[1]/cam[2]+k[1, 2]
        if not (2 <= u < depth.shape[1]-2 and 2 <= v < depth.shape[0]-2):
            return False
        ray = depth[int(v)-2:int(v)+3, int(u)-2:int(u)+3]
        ray = ray[np.isfinite(ray)]
        return bool(len(ray)) and float(np.median(ray)) > cam[2]+.5

    def update(self, boxes, depth, intrinsic, mount, pose, dt=None):
        """Robot-frame (xy, velocity, sigma) of the protected people after this frame."""
        if pose is None or depth is None:
            self.tracks, self.last, self.found = [], [], []
            return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
        depth = np.asarray(depth, float).squeeze()
        rot, origin = _to_world(pose)
        dt = self.dt_s if dt is None else float(np.clip(dt, 0., 2.))
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt*dt/2, 0], [0, dt*dt/2], [dt, 0], [0, dt]])
        Q = G @ G.T*ACCEL_NOISE**2
        for t in self.tracks:
            t['x'], t['P'] = F @ t['x'], F @ t['P'] @ F.T+Q
            t['seen'] = False
        found = self._place(boxes, depth, intrinsic, mount)
        self.found = found
        self.last = []
        free = list(range(len(found)))
        for t in sorted(self.tracks, key=lambda t: np.trace(t['P'][:2, :2])):
            if not free:
                break
            gate = 1.+2*math.sqrt(np.trace(t['P'][:2, :2]))
            d = [np.linalg.norm(found[i][0] @ rot.T+origin-t['x'][:2]) for i in free]
            j = int(np.argmin(d))
            if d[j] > gate:
                continue
            xy, conf, box = found[free.pop(j)]
            z = xy @ rot.T+origin
            r = (.15+.05*float(np.hypot(*xy)))**2
            H = np.eye(2, 4)
            S = H @ t['P'] @ H.T+np.eye(2)*r
            K = t['P'] @ H.T @ np.linalg.inv(S)
            t['x'] = t['x']+K @ (z-H @ t['x'])
            t['P'] = (np.eye(4)-K @ H) @ t['P']
            speed = float(np.hypot(*t['x'][2:]))
            if speed > MAX_OBSTACLE_M_S:
                t['x'][2:] *= MAX_OBSTACLE_M_S/speed
            t['seen'], t['hits'] = True, t['hits']+1
            self.last.append(dict(id=t['id'], box=box, conf=round(conf, 3)))
        for i in free:
            xy, conf, box = found[i]
            r = (.15+.05*float(np.hypot(*xy)))**2
            self.tracks.append(dict(id=self.next_id, x=np.r_[xy @ rot.T+origin, 0., 0.], P=np.diag([r, r, 1., 1.]), seen=True, hits=1))
            self.last.append(dict(id=self.next_id, box=box, conf=round(conf, 3)))
            self.next_id += 1
        kept = []
        for t in self.tracks:
            local = (t['x'][:2]-origin) @ rot
            sigma = math.sqrt(max(np.linalg.eigvalsh(t['P'][:2, :2])))
            t['missed_s'] = 0. if t['seen'] else t.get('missed_s', 0.)+dt
            away = float(local @ (t['x'][2:] @ rot)) > 0           # moving away from the robot
            if (np.hypot(*local) > TRACK_M+1. or sigma > DROP_SIGMA_M or t['missed_s'] > MISSED_S+1e-6
                    or (local[0] < BEHIND_M and away)):
                continue
            if not t['seen'] and (t['hits'] < 2 or self._cleared(local, depth, intrinsic, mount)):
                continue        # a detection never repeated in the next frame, or a ray that reaches past the body
            t['local'], t['sigma'] = local, sigma
            t['sigma_v'] = math.sqrt(max(np.linalg.eigvalsh(t['P'][2:, 2:])))
            kept.append(t)
        self.tracks = kept
        if not kept:
            return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
        return (np.array([t['local'] for t in kept]), np.array([t['x'][2:] @ rot for t in kept]),
                np.array([min(t['sigma'], SIGMA_MAX_M) for t in kept]))


class TrajectoryShield:
    """FLUX trajectory, then FLUX's other candidates, then a DWA-style safety filter against tracked
    people (PASS, RESELECT, DWA, HOLD)."""
    def __init__(self, half_height_m):
        self.half_height_m = half_height_m
        self.stats = dict(frames=0, kept=0, reselected=0, dwa=0, blocked=0)
        self.motion = MotionTracker()
        self.people = PersonTracker(half_height_m)
        self.arcs = dwa_arcs(ARC_SPEEDS_M_S, ARC_RATES_RPS, HORIZON_S)
        self.gentle = [(a, v, 'gentle_arc', None) for a, v in dwa_arcs((V_REF_M_S,), GENTLE_RATES_RPS, EARLY_S)]
        self.reverse = dwa_arcs((REVERSE_M_S,), REVERSE_RATES_RPS, REVERSE_S)
        self.reset()

    def reset(self):
        self.side, self.clear = None, 0
        self.blocked = False
        self.alpha, self.state = 1., 'PASS'
        self.details = self.visual = self.pose = self.scene = None
        self.fresh = False
        self.points = np.empty((0, 3))
        self.motion.reset()
        self.people.reset()

    def release(self):
        """A new target: forget the detour side."""
        self.side, self.clear = None, 0

    def observe_people(self, boxes, depth, intrinsic, mount, pose, dt=None):
        self.pose = pose
        self.people.update(boxes, depth, intrinsic, mount, pose, dt=dt)

    def perceive(self, boxes, depth, intrinsic, mount, pose, points=None, dt=None):
        """Update people and moving surfaces from one RGB-D frame, in any mode, `dt` seconds after the last."""
        self.observe_people(boxes, depth, intrinsic, mount, pose, dt=dt)
        if points is None:
            points = robot_points(depth, intrinsic, mount) if depth is not None else np.empty((0, 3))
        self.points = points
        self.scene, self.fresh = self._protected(points, pose, intrinsic, mount), True
        return self.scene

    def risk(self):
        """Nearest protected person: distance and closing speed (positive when approaching), or None."""
        if self.scene is None or not self.scene[6]:
            return None
        xy, vel = self.scene[0][-self.scene[6]:], self.scene[1][-self.scene[6]:]
        d = np.linalg.norm(xy, axis=1)
        i = int(np.argmin(d))
        return dict(distance_m=round(float(d[i]), 2), closing_m_s=round(float(-(xy[i] @ vel[i])/max(d[i], 1e-6)), 2))

    def _people(self):
        people = [t for t in self.people.tracks if 'local' in t]
        if not people or self.pose is None:
            return np.empty((0, 2)), np.empty((0, 2)), np.empty(0), np.empty((0, 2))
        rot, _ = _to_world(self.pose)
        return (np.array([t['local'] for t in people]), np.array([t['x'][2:] @ rot for t in people]),
                np.full(len(people), PERSON_REACH_M), np.array([[t.get('sigma', 0.), t.get('sigma_v', 0.)] for t in people]))

    def _in_person_box(self, cells, intrinsic, mount):
        """Upright cells that lie inside a person box this frame, at a range consistent with that person."""
        found = getattr(self.people, 'found', [])
        if not len(cells) or not found or intrinsic is None or mount is None:
            return np.zeros(len(cells), bool)
        k = np.asarray(intrinsic, float)
        mount = np.asarray(mount, float)
        robot = np.c_[cells, np.full(len(cells), 1.-self.half_height_m)]     # torso height above the floor
        cam = (robot-mount[:3, 3]) @ mount[:3, :3]
        ahead = cam[:, 2] > .1
        u = np.where(ahead, k[0, 0]*cam[:, 0]/np.maximum(cam[:, 2], .1)+k[0, 2], -1e9)
        rng = np.linalg.norm(cells, axis=1)
        inside = np.zeros(len(cells), bool)
        for at, _, (x1, _, x2, _) in found:
            pad = .1*(x2-x1)
            inside |= ahead & (u >= x1-pad) & (u <= x2+pad) & (np.abs(rng-float(np.hypot(*at))) < BOX_DEPTH_M)
        return inside

    def _protected(self, points, pose, intrinsic=None, mount=None):
        cells = upright_obstacles(points, self.half_height_m, reach_m=TRACK_M)
        moving, velocity = self.motion.update(cells, pose)
        moving &= np.linalg.norm(cells, axis=1) > MOTION_MIN_M if len(cells) else moving
        pxy, pvel, preach, psig = self._people()
        xy = np.vstack((cells[moving].reshape(-1, 2), pxy))
        vel = np.vstack((velocity[moving].reshape(-1, 2), pvel))
        reach = np.r_[np.full(int(moving.sum()), CONTACT_M), preach]
        sig = np.vstack((np.zeros((int(moving.sum()), 2)), psig))
        # Static surfaces: upright cells that are neither moving nor a detected person's body.
        static = cells[~moving] if len(cells) else cells.reshape(-1, 2)
        if len(static) and intrinsic is not None:
            static = static[~self._in_person_box(static, intrinsic, mount)]
        elif len(static) and len(pxy):          # no camera model: the body is the cells near a tracked person
            static = static[(np.linalg.norm(static[:, None]-pxy[None], axis=2) > .6).all(1)]
        return xy, vel, reach, sig, static, int(moving.sum()), len(pxy)

    def _free(self, path, speed, speed_m_s, scene, horizon_s=HORIZON_S, *, people=True, walls=True,
              wall_m=math.inf, radius_m=ROBOT_RADIUS_M):
        """Judge `path` driven toward `speed` from the current speed, on one time grid for robot and people,
        over the horizon and the braking tail that follows it.

        Returns (distance along the path to the first blocked sample, inf if none; length judged up to the
        horizon; what blocks it; gap change to near people; first conflict (forward, left, time)).
        Beyond its end the path continues along its end tangent for people; walls are checked only on the
        drawn path within `wall_m`. A person outside the 0.85 m margin may not be met inside it, growing
        with the track's position and velocity uncertainty; a person inside the margin may not come within
        the 0.75 m contact distance nor closer than now; a person already in contact only allows paths
        that do not close in."""
        xy, vel, reach, sig, static = scene[:5]
        p = np.vstack((np.zeros(2), np.asarray(path, float)[:, :2]))
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        visible = float(arc[-1])
        tau, s = _profile(float(speed_m_s), max(abs(float(speed)), .05), horizon_s)
        at_horizon = float(s[min(int(round(horizon_s/.1)), len(s)-1)])
        if visible < s[-1]:
            tangent = p[-1]-p[-2] if visible > .05 else np.array([1., 0.])
            tangent = tangent/max(np.linalg.norm(tangent), 1e-6)
            p, arc = np.vstack((p, p[-1]+tangent*(s[-1]-visible+.1))), np.r_[arc, s[-1]+.1]
        pts = np.c_[np.interp(s, arc, p[:, 0]), np.interp(s, arc, p[:, 1])]
        wall = np.zeros(len(s), bool)
        person = np.zeros(len(s), bool)
        gain = math.inf
        if walls and static is not None and len(static):
            wall = (np.linalg.norm(pts[:, None]-static[None], axis=2) < radius_m).any(1) & (s > 0) & (s <= min(visible, wall_m)+1e-9)
        if people and len(xy):
            d = np.linalg.norm(pts[:, None]-(xy[None]+tau[:, None, None]*vel[None]), axis=2)
            d0 = np.linalg.norm(xy, axis=1)
            grow = np.minimum(SIGMA_MAX_M, np.hypot(sig[:, 0][None], sig[:, 1][None]*tau[:, None]))
            hard = np.minimum(reach, HARD_M)
            outside, margin = d0 >= reach, (d0 < reach) & (d0 >= hard)
            # inside the margin the uncertainty may use the remaining gap to the contact distance, no more
            room = np.maximum(d0-hard-ESCAPE_TOL_M, 0.)[None]
            blocked = ((outside[None] & (d < reach[None]+grow)) |
                       (margin[None] & (d < hard[None]+np.minimum(grow, room))) |
                       (~outside & ~margin)[None] & (d < d0[None]-ESCAPE_TOL_M))
            person = blocked.any(1)
            near = d0 < reach+.3
            if near.any():
                k = min(int(round(horizon_s/.1)), len(s)-1)
                gain = float(np.min(d[k, near]-d0[near]))
        bad = wall | person
        length = min(visible, at_horizon)
        if not bad.any():
            return math.inf, length, None, gain, None
        first = int(bad.argmax())
        contact = [round(float(pts[first, 0]), 3), round(float(pts[first, 1]), 3), round(float(tau[first]), 2)]
        return float(s[first]), length, 'person' if person[first] else 'wall', gain, contact

    def _done(self, action, record, path=None, alpha=1., blocked=False):
        self.blocked, self.alpha = blocked, alpha
        if not blocked:
            self.details = None
        self.stats[action] += 1
        self.state = dict(kept='PASS', reselected='RESELECT', dwa='DWA', blocked='HOLD')[action]
        record.update(action=action, state=self.state, alpha=alpha)
        return path, record

    def check_primitive(self, path, speed, speed_m_s):
        """A short scripted motion along `path` toward `speed`: (executable, what blocks it) over the short
        horizon and its braking tail, people and the robot footprint on upright surfaces."""
        if self.scene is None:
            return True, None
        free = self._free(path, speed, speed_m_s, self.scene, SHORT_S, radius_m=NATIVE_RADIUS_M)
        return bool(np.isinf(free[0])), free[2]

    def select(self, candidates, scores, native, points, speed_m_s, pose=None):
        """The path to execute instead of FLUX's (None keeps it) and the record of the decision.

        FLUX's path runs while it is clear of people for 3.5 s and its next 0.3 s and braking tail clear the robot body.
        Otherwise, every substitute must first be executable over the short horizon with its braking tail.
        The order is: FLUX's own candidates clear for 3.5 s, in FLUX's score order; a gentle full-speed arc
        clear for 3.5 s; FLUX's path while clear for 2 s; FLUX's candidates clear for 2 s; then FLUX's
        candidates slower and arcs up to the full turn rate. Nothing usable stops the robot."""
        if pose is not None:
            self.pose = pose
        candidates, native = np.asarray(candidates, float)[:, :, :2], np.asarray(native, float)[:, :2]
        if not self.fresh:                      # nothing perceived since the last decision: judge `points` now
            self.points = points
            self.scene = self._protected(points, self.pose)
        self.fresh = False
        scene = self.scene
        xy, vel, reach = scene[:3]
        self.stats['frames'] += 1
        d_near = np.linalg.norm(xy, axis=1) if len(xy) else np.zeros(0)
        held = self.blocked and bool((d_near < reach+.5).any())     # a stop is held only while someone is near
        early = self._free(native, V_REF_M_S, speed_m_s, scene, EARLY_S, walls=False)
        own = self._free(native, V_REF_M_S, speed_m_s, scene, HORIZON_S, walls=False)[0]
        footing = self._free(native, V_REF_M_S, speed_m_s, scene, NATIVE_SHORT_S, people=False, radius_m=NATIVE_RADIUS_M)
        record = dict(stop_m=round(guard_distance(speed_m_s), 3), native_free_m=_finite(own), moving=scene[5], people=scene[6])
        protected = [[round(float(v), 3) for v in (*p, *q, r)] for p, q, r in zip(xy, vel, reach)]
        if np.isinf(early[0]) and np.isinf(footing[0]) and not held:
            self.clear += 1
            if self.clear >= REARM_FRAMES:
                self.side = None
            self.visual = dict(protected=protected, pool=[], safe=[], chosen=None, counterfactual=None)
            return self._done('kept', record)
        self.clear = 0
        conflict = early if not np.isinf(early[0]) else footing
        counterfactual = dict(path=np.round(native, 3).tolist(), contact=conflict[4])
        if conflict[4] is not None:
            record['conflict_s'] = conflict[4][2]
        record['conflict_with'] = conflict[2]
        K = len(candidates)
        rank = np.argsort(np.argsort(-np.asarray(scores, float).reshape(-1)[:K])) if scores is not None and len(scores) >= K else np.arange(K)

        def heading(path):
            p = np.vstack((np.zeros(2), path[:, :2]))
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            at = min(1., arc[-1])
            return math.atan2(np.interp(at, arc, p[:, 1]), np.interp(at, arc, p[:, 0]))
        base = heading(native)
        # Crossing people still ahead: passing on the side they walk to is passing in front of them.
        ahead = (xy[:, 0] > 0) & (np.abs(vel[:, 1]) > CROSSING_M_S) if len(xy) else np.zeros(0, bool)
        walk = np.sign(vel[ahead, 1]).sum() if ahead.any() else 0.

        def costs(pool):
            dev = np.array([(heading(p)-base+math.pi) % (2*math.pi)-math.pi for p, _, _, _ in pool])
            own_cost = np.array([SCORE_RAD*rank[i]/max(K-1, 1) if kind == 'flux' else ARC_RAD+abs(dv)
                                 for (_, _, kind, i), dv in zip(pool, dev)])
            cost = own_cost+BEHIND_RAD*((np.sign(dev) == np.sign(walk)) & (walk != 0))
            if self.side is not None:
                cost += SIDE_RAD*((np.sign(dev) != self.side) & (np.abs(dev) > .05))
            return dev, cost+SPEED_RAD*np.array([V_REF_M_S-abs(v) for _, v, _, _ in pool])

        def take(action, pool, free, usable):
            dev, cost = costs(pool)
            chosen = int(np.flatnonzero(usable)[np.argmin(cost[usable])])
            path, v, kind, index = pool[chosen]
            if abs(dev[chosen]) > .05:
                self.side = float(np.sign(dev[chosen]))
            self.visual = dict(protected=protected, pool=[np.round(p[:, :2], 3).tolist() for p, _, _, _ in pool],
                               safe=np.isinf(free).tolist(), chosen=chosen, counterfactual=counterfactual)
            record.update(kind=kind, heading_dev_deg=round(math.degrees(dev[chosen]), 1), path_speed_m_s=v,
                          flux_index=index, flux_rank=None if index is None else int(rank[index]))
            return self._done(action, record, path, abs(v)/V_REF_M_S)

        def executable(pool):
            rows = [self._free(p, v, speed_m_s, scene, SHORT_S) for p, v, _, _ in pool]
            return np.array([np.isinf(r[0]) for r in rows])

        def judge(pool, horizon):
            # FLUX's far walls are FLUX's to avoid; arcs are checked against walls along their whole length.
            rows = [self._free(p, abs(v), speed_m_s, scene, horizon, walls=(kind != 'flux')) for p, v, kind, _ in pool]
            return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]),
                    [r[2] for r in rows], np.array([r[3] for r in rows]))

        own_pool = [(c, V_REF_M_S, 'flux', i) for i, c in enumerate(candidates)]
        if not held:
            ok_own = executable(own_pool)
            for horizon, pool, ok, action in ((EARLY_S, own_pool, ok_own, 'reselected'),
                                              (EARLY_S, self.gentle, None, 'dwa'),
                                              (HORIZON_S, None, None, 'kept'),
                                              (HORIZON_S, own_pool, ok_own, 'reselected')):
                if action == 'kept':
                    if np.isinf(own) and np.isinf(footing[0]):
                        self.visual = dict(protected=protected, pool=[], safe=[], chosen=None, counterfactual=counterfactual)
                        return self._done('kept', record)
                    continue
                if ok is None:
                    ok = executable(pool)
                free, lengths, _, _ = judge(pool, horizon)
                usable = ok & np.isinf(free) & (lengths >= MIN_DETOUR_M)
                if usable.any():
                    record['reselect_horizon_s'] = horizon
                    return take(action, pool, free, usable)
        pool = [(c, v*V_REF_M_S, 'flux', i) for v in FLUX_SPEEDS for i, c in enumerate(candidates)]+[(a, v, 'arc', None) for a, v in self.arcs]

        def fallback(pool):
            ok = executable(pool)
            free, lengths, reasons, gain = judge(pool, HORIZON_S)
            usable = ok & np.isinf(free) & (lengths >= MIN_DETOUR_M)
            if held:                     # leave a stop only on a path that opens the gap to a near person
                usable &= gain >= HOLD_OPEN_M
            elif not usable.any():       # clear for longer than the stopping distance at that speed
                usable = ok & np.array([f > guard_distance(abs(v))+.1 for f, (_, v, _, _) in zip(free, pool)]) & (lengths >= MIN_DETOUR_M)
            return free, usable, reasons
        free, usable, reasons = fallback(pool)
        d0 = np.linalg.norm(xy, axis=1) if len(xy) else np.zeros(0)
        closing = (np.einsum('ij,ij->i', xy, vel)/np.maximum(d0, 1e-6) < -CROSSING_M_S) & (d0 < reach+.5) if len(xy) else d0 > 0
        speed_in = -np.einsum('ij,ij->i', xy, vel)/np.maximum(d0, 1e-6) if len(xy) else d0
        # Backing up has no rear view; when enabled, only away from a person slower than the reverse speed.
        if REVERSE_ENABLED and not usable.any() and closing.any() and speed_in[closing].max() < -REVERSE_M_S:
            pool = pool+[(a, v, 'reverse', None) for a, v in self.reverse]
            free, usable, reasons = fallback(pool)
        record.update(safe_paths=int(np.isinf(free).sum()), blocked_by_person=reasons.count('person'), blocked_by_wall=reasons.count('wall'))
        if usable.any():
            return take('dwa', pool, free, usable)
        self.visual = dict(protected=protected, pool=[np.round(p[:, :2], 3).tolist() for p, _, _, _ in pool],
                           safe=np.isinf(free).tolist(), chosen=None, counterfactual=counterfactual)
        self.details = dict(distance_m=round(float(min(own, conflict[0])), 2), limit_m=round(guard_distance(speed_m_s), 2), **clearances(self.points, self.half_height_m))
        return self._done('blocked', record, None, 0., blocked=True)


_PROFILES = {}


def _profile(v0, vt, horizon_s, dt=.1):
    """Times and distances driven toward speed `vt` from `v0` under the shared acceleration limit over the
    horizon, then braking to rest: the tail the robot needs to stop at the end of any judged path."""
    key = (round(v0, 2), round(vt, 2), round(horizon_s, 2))
    if key not in _PROFILES:
        v, s, t = max(0., key[0]), 0., 0.
        times, dists = [0.], [0.]
        for _ in range(int(round(horizon_s/dt))):
            v = min(vt, v+DECEL_M_S2*dt) if v < vt else max(vt, v-DECEL_M_S2*dt)
            s, t = s+v*dt, t+dt
            times.append(t)
            dists.append(s)
        while v > 1e-6:
            v = max(0., v-DECEL_M_S2*dt)
            s, t = s+v*dt, t+dt
            times.append(t)
            dists.append(s)
        _PROFILES[key] = (np.array(times), np.array(dists))
    return _PROFILES[key]


def dwa_arcs(speeds, rates, horizon_s, dt_s=.1):
    """Constant-curvature arcs (forward, left) for each speed and turn rate over the horizon."""
    t = np.arange(1, round(horizon_s/dt_s)+1)*dt_s
    arcs = []
    for v in speeds:
        for w in rates:
            if abs(w) < 1e-9:
                xy = np.c_[v*t, 0*t]
            else:
                xy = np.c_[v/w*np.sin(w*t), v/w*(1-np.cos(w*t))]
            arcs.append((xy, v))
    return arcs


def _finite(value):
    return round(float(value), 3) if np.isfinite(value) else None
