"""A 2.5D height map built from measured RGB-D views and ideal poses, for System 2 route checks.

Cells keep the lowest and highest measured surface within body height of the robot's
ground at capture time. A cell is walkable when its own height span is within one step,
and a move between cells is allowed when their floors differ by at most one step, so
stairs and kerbs are walkable while walls and furniture are not. Planning is A* over
known walkable cells with obstacle inflation; nothing here moves the robot.
"""
import heapq
import math

import numpy as np
from PIL import Image, ImageDraw

UNKNOWN, FREE, BLOCKED = 0, 1, 2
_STEPS = [(-1, 0, 1.), (1, 0, 1.), (0, -1, 1.), (0, 1, 1.),
          (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]


class HeightMap:
    def __init__(self, origin_cm, *, size_m=200., cell_m=.2, step_m=.35, body_m=1.0, radius_m=.32):
        self.cell, self.step, self.body, self.radius = cell_m, step_m, body_m, radius_m
        self.n = int(size_m/cell_m)
        self.origin = np.asarray(origin_cm[:2], float)/100.-size_m/2
        self.zmin = np.full((self.n, self.n), np.inf, np.float32)
        self.zmax = np.full((self.n, self.n), -np.inf, np.float32)
        self.walked = np.zeros((self.n, self.n), bool)
        self.trail = []

    # ----- building --------------------------------------------------------
    def cell_of(self, xy_m):
        ij = np.floor((np.asarray(xy_m, float)-self.origin)/self.cell).astype(int)
        return np.clip(ij, 0, self.n-1)

    def center(self, ij):
        return self.origin+(np.asarray(ij, float)+.5)*self.cell

    def add_pose(self, pose_cm, half_height_m):
        xy = np.asarray(pose_cm[:2], float)/100.
        ground = pose_cm[2]/100.-half_height_m
        self.trail.append((float(xy[0]), float(xy[1])))
        i, j = self.cell_of(xy)
        r = max(1, int(round(.2/self.cell)))
        sl = (slice(max(0, i-r), i+r+1), slice(max(0, j-r), j+r+1))
        self.walked[sl] = True
        self.zmin[sl] = np.minimum(self.zmin[sl], ground)
        self.zmax[sl] = np.maximum(self.zmax[sl], ground)

    def integrate(self, depth_m, intrinsic, camera_pose_cm_deg, robot_pose_cm, half_height_m, *, stride=4, max_range_m=12.):
        from rac_harness.geometry.pointgoal import camera_to_robot
        depth = np.asarray(depth_m, float).squeeze()[::stride, ::stride]
        h, w = depth.shape
        v, u = np.mgrid[0:h, 0:w]
        k = np.asarray(intrinsic, float)
        x = ((u*stride)-k[0, 2])/k[0, 0]*depth
        y = ((v*stride)-k[1, 2])/k[1, 1]*depth
        ok = np.isfinite(depth) & (depth > .05) & (depth < max_range_m)
        cam = np.stack([x[ok], y[ok], depth[ok]], 1)
        t = camera_to_robot(camera_pose_cm_deg, robot_pose_cm)
        flu = cam @ t[:3, :3].T + t[:3, 3]
        ground = -half_height_m
        keep = flu[:, 2] < ground+self.body
        flu = flu[keep]
        yaw = math.radians(robot_pose_cm[4])
        wx = robot_pose_cm[0]/100.+flu[:, 0]*math.cos(yaw)+flu[:, 1]*math.sin(yaw)
        wy = robot_pose_cm[1]/100.+flu[:, 0]*math.sin(yaw)-flu[:, 1]*math.cos(yaw)
        wz = robot_pose_cm[2]/100.+flu[:, 2]
        ij = np.floor((np.stack([wx, wy], 1)-self.origin)/self.cell).astype(int)
        inside = (ij >= 0).all(1) & (ij < self.n).all(1)
        ij, wz = ij[inside], wz[inside].astype(np.float32)
        np.minimum.at(self.zmin, (ij[:, 0], ij[:, 1]), wz)
        np.maximum.at(self.zmax, (ij[:, 0], ij[:, 1]), wz)

    def classes(self):
        known = np.isfinite(self.zmin)
        grid = np.zeros((self.n, self.n), np.uint8)
        grid[known] = FREE
        grid[known & (self.zmax-self.zmin > self.step) & ~self.walked] = BLOCKED
        return grid

    # ----- planning --------------------------------------------------------
    def plan(self, start_cm, target_cm=None, *, toward_cm=None, snap_m=1.5):
        """A* from the robot to a target. Toward a target off known ground, go to the
        frontier (known walkable ground next to unseen ground) that minimises route length
        plus straight distance to the target, as in classic frontier exploration."""
        grid = self.classes()
        blocked = grid == BLOCKED
        r = int(math.ceil((self.radius-self.cell/2)/self.cell))
        inflated = blocked.copy()
        for di in range(-r, r+1):
            for dj in range(-r, r+1):
                if di*di+dj*dj <= r*r:
                    inflated |= np.roll(np.roll(blocked, di, 0), dj, 1)
        walk = (grid == FREE) & ~inflated | self.walked
        near = np.zeros_like(blocked)
        for di in range(-r-2, r+3):
            for dj in range(-r-2, r+3):
                near |= np.roll(np.roll(blocked, di, 0), dj, 1)
        start = tuple(self.cell_of(np.asarray(start_cm[:2])/100.))
        walk[start] = True
        z = np.where(np.isfinite(self.zmin), self.zmin, 0.)
        if target_cm is not None:
            goal = self._snap(walk, tuple(self.cell_of(np.asarray(target_cm[:2])/100.)), snap_m)
            if goal is None:
                return dict(reachable=False, reason='target is not on known walkable ground')
            heuristic_to = goal
        else:
            goal, heuristic_to = None, tuple(self.cell_of(np.asarray(toward_cm[:2])/100.))
        frontier = None
        if goal is None:
            unknown = grid == UNKNOWN
            edge = np.zeros_like(unknown)
            edge[1:] |= unknown[:-1]; edge[:-1] |= unknown[1:]
            edge[:, 1:] |= unknown[:, :-1]; edge[:, :-1] |= unknown[:, 1:]
            frontier = walk & edge
        best = None
        options = {}
        open_q = [(0., start)]
        cost = {start: 0.}
        came = {}
        while open_q:
            _, cur = heapq.heappop(open_q)
            if goal is not None and cur == goal:
                best = cur
                break
            if goal is None and frontier[cur] and math.hypot(cur[0]-start[0], cur[1]-start[1])*self.cell >= 1.5:
                rest = math.hypot(cur[0]-heuristic_to[0], cur[1]-heuristic_to[1])
                score = cost[cur]+rest
                if best is None or score < best[0]:
                    best = (score, cur)
                sector = int((math.degrees(math.atan2(cur[1]-start[1], cur[0]-start[0]))+360) % 360 // 45)
                if sector not in options or score < options[sector][0]:
                    options[sector] = (score, cur)
            for di, dj, d in _STEPS:
                nxt = (cur[0]+di, cur[1]+dj)
                if not (0 <= nxt[0] < self.n and 0 <= nxt[1] < self.n) or not walk[nxt]:
                    continue
                if abs(z[nxt]-z[cur]) > self.step:
                    continue
                g = cost[cur]+d*(2. if near[nxt] else 1.)
                if g < cost.get(nxt, math.inf):
                    cost[nxt], came[nxt] = g, cur
                    h = math.hypot(heuristic_to[0]-nxt[0], heuristic_to[1]-nxt[1]) if goal is not None else 0.
                    heapq.heappush(open_q, (g+h, nxt))
        if goal is not None and best is None:
            return dict(reachable=False, reason='no walkable route through known ground')
        if goal is None and best is None:
            return dict(reachable=False, reason='no unexplored edge is reachable over known ground', length_m=0.)
        end = best if goal is not None else best[1]
        path = [end]
        while path[-1] in came:
            path.append(came[path[-1]])
        path.reverse()
        world = [self.center(c) for c in path]
        length = sum(math.dist(a, b) for a, b in zip(world, world[1:]))
        result = dict(reachable=goal is not None, path_world_m=[[round(float(x), 2) for x in p] for p in world],
                      length_m=round(length, 1))
        if goal is None:
            target = np.asarray(toward_cm[:2])/100.
            result['end_to_target_m'] = round(math.dist(world[-1], target), 1)
            ranked = sorted(options.values())[:4]
            result['frontiers_world_m'] = [dict(xy_m=[round(float(v), 2) for v in self.center(c)],
                route_m=round(cost[c]*self.cell, 1), then_to_target_m=round(math.dist(self.center(c), target), 1)) for _, c in ranked]
        return result

    def _snap(self, walk, cell, snap_m):
        if walk[cell]:
            return cell
        r = int(snap_m/self.cell)
        i0, j0 = max(0, cell[0]-r), max(0, cell[1]-r)
        sub = np.argwhere(walk[i0:cell[0]+r+1, j0:cell[1]+r+1])
        if not len(sub):
            return None
        d = (sub[:, 0]+i0-cell[0])**2+(sub[:, 1]+j0-cell[1])**2
        best = sub[int(np.argmin(d))]
        return (int(best[0]+i0), int(best[1]+j0)) if d.min() <= r*r else None

    def clearance(self, pose_cm, *, max_m=8.):
        """Walkable distance along the four body directions, stopping at obstacles or unknown ground."""
        grid = self.classes()
        z = self.zmin
        out = {}
        yaw = math.radians(pose_cm[4])
        start = np.asarray(pose_cm[:2], float)/100.
        for name, (f, l) in dict(ahead_m=(1, 0), right_m=(0, -1), behind_m=(-1, 0), left_m=(0, 1)).items():
            direction = np.array([f*math.cos(yaw)+l*math.sin(yaw), f*math.sin(yaw)-l*math.cos(yaw)])
            last, dist = self.cell_of(start), 0.
            for s in np.arange(self.cell, max_m+1e-6, self.cell/2):
                c = tuple(self.cell_of(start+direction*s))
                side = [tuple(self.cell_of(start+direction*s+np.array([-direction[1], direction[0]])*o))
                        for o in (-self.radius, self.radius)]
                if any(grid[x] != FREE and not self.walked[x] for x in [c, *side]) or abs(z[c]-z[tuple(last)]) > self.step:
                    break
                last, dist = c, s
            out[name] = round(float(dist), 1)
        return out

    # ----- drawing ---------------------------------------------------------
    def render(self, pose_cm, goal_cm, *, path_world_m=None, size=512):
        """Heading-up map: robot at the centre facing up, left is left; 1 grid line per 5 m."""
        grid = self.classes()
        xy = np.asarray(pose_cm[:2], float)/100.
        goal = None if goal_cm is None else np.asarray(goal_cm[:2], float)/100.
        known = np.argwhere(grid != UNKNOWN)
        reach = 10.
        if len(known):
            reach = max(reach, float(np.percentile(np.linalg.norm(self.center(known)-xy, axis=1), 99))+2)
        if goal is not None:
            reach = max(reach, math.dist(xy, goal)+2)
        reach = min(40., reach)
        scale = size/(2*reach)
        yaw = math.radians(pose_cm[4])
        v, u = np.mgrid[0:size, 0:size]
        fwd = (size/2-v)/scale
        left = (size/2-u)/scale
        wx = xy[0]+fwd*math.cos(yaw)+left*math.sin(yaw)
        wy = xy[1]+fwd*math.sin(yaw)-left*math.cos(yaw)
        ij = np.floor((np.stack([wx, wy], -1)-self.origin)/self.cell).astype(int)
        inside = (ij >= 0).all(-1) & (ij < self.n).all(-1)
        ij = np.clip(ij, 0, self.n-1)
        cls = np.where(inside, grid[ij[..., 0], ij[..., 1]], UNKNOWN)
        height = np.where(inside, self.zmin[ij[..., 0], ij[..., 1]], np.nan)
        ground = pose_cm[2]/100.-.32
        image = np.full((size, size, 3), 205, np.uint8)
        rel = np.clip((np.nan_to_num(height, nan=ground)-ground)/3., -1, 1)
        free = cls == FREE
        image[free] = np.stack([250-60*np.clip(rel, 0, 1), 250-40*np.abs(rel), 250-60*np.clip(-rel, 0, 1)], -1)[free].astype(np.uint8)
        image[cls == BLOCKED] = (45, 45, 45)
        picture = Image.fromarray(image)
        draw = ImageDraw.Draw(picture)

        def px(world):
            d = np.asarray(world, float)-xy
            f = d[0]*math.cos(yaw)+d[1]*math.sin(yaw)
            l = d[0]*math.sin(yaw)-d[1]*math.cos(yaw)
            return (size/2-l*scale, size/2-f*scale)
        for k in range(-int(reach//5), int(reach//5)+1):
            c = size/2+k*5*scale
            draw.line([(c, 0), (c, size)], fill=(225, 225, 225))
            draw.line([(0, c), (size, c)], fill=(225, 225, 225))
        if len(self.trail) > 1:
            draw.line([px(p) for p in self.trail], fill=(40, 90, 220), width=2)
        if path_world_m and len(path_world_m) > 1:
            draw.line([px(p) for p in path_world_m], fill=(220, 0, 200), width=3)
        if goal is not None:
            gx, gy = px(goal)
            gx, gy = min(size-6, max(6, gx)), min(size-6, max(6, gy))
            draw.line([(gx-7, gy-7), (gx+7, gy+7)], fill=(220, 30, 30), width=3)
            draw.line([(gx-7, gy+7), (gx+7, gy-7)], fill=(220, 30, 30), width=3)
        c = size/2
        draw.polygon([(c, c-9), (c-6, c+6), (c+6, c+6)], fill=(230, 60, 20))
        return picture, dict(metres_per_pixel=round(1/scale, 3), half_width_m=round(reach, 1))
