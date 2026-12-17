"""Planar Go2-W and Dingo-O control using a native swept box and optional visual wheels."""
import json
import math
from pathlib import Path

import numpy as np

from rac_harness.robot_visuals import add_mesh_section, vector


def xyz(value):
    return np.array([value[key] for key in 'XYZ'], dtype=float)


def cube(rig, position):
    before = set(rig.request('vget /objects').split())
    rig.request('vset /objects/spawn_cube_wo_annotation '+' '.join(map(str, position)))
    actor, = set(rig.request('vget /objects').split()) - before
    return actor


def rotation(yaw=0., pitch=0.):
    return dict(Pitch=float(pitch), Yaw=float(yaw), Roll=0.)


TRACE_DRAW = dict(DrawDebugType='None', bIgnoreSelf=True, DrawTime=0,
                  TraceColor=dict(R=1,G=0,B=0,A=1), TraceHitColor=dict(R=0,G=1,B=0,A=1))


def floor_z(rig, actor, x, y, z):
    hit = rig.call('class:KismetSystemLibrary', 'LineTraceSingle', WorldContextObject=actor,
                   Start=vector([x, y, z+4]), End=vector([x, y, z-4]),
                   TraceChannel='TraceTypeQuery1', bTraceComplex=False, ActorsToIgnore=[actor],
                   **TRACE_DRAW)
    return hit['OutHit']['ImpactPoint']['Z'] if hit['ReturnValue'] else None


def axes(yaw):
    angle = math.radians(yaw)
    return np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])


def spawn_evaluation_box(sim, rig, dimensions, start, *, min_floor_normal=.99, floor_at_start=None):
    root = sim.robot_name
    rig.call(root, 'SetActorEnableCollision', bNewActorEnableCollision=False)
    rig.call(root, 'SetActorHiddenInGame', bNewHidden=True)
    sim.api.set_move_bp(root, [0., 0.])
    hit = rig.call('class:KismetSystemLibrary','LineTraceSingle',WorldContextObject=root,
                   Start=vector(start),End=vector([*start[:2], start[2]-160.]),
                   TraceChannel='TraceTypeQuery1',bTraceComplex=False,ActorsToIgnore=[root],**TRACE_DRAW)
    if not hit['ReturnValue'] or hit['OutHit']['ImpactNormal']['Z'] < min_floor_normal:
        raise RuntimeError('box body start has no supporting floor')
    center_height = dimensions[2]/2+.5
    floor = hit['OutHit']['ImpactPoint']['Z']
    if floor_at_start is not None:
        floor = floor_at_start(root, floor)
        if floor is None:
            raise RuntimeError('box body start lacks ground support across its footprint')
    center = [*start[:2], floor+center_height]
    actor = cube(rig,center)
    return actor, center, center_height


class SweptBoxDrive:
    def __init__(self, rig, actor, dimensions):
        self.rig, self.actor = rig, actor
        self.size = np.asarray(dimensions, dtype=float)
        self.window_hit = False
        box = rig.call(actor, 'GetActorBounds', bOnlyCollidingComponents=True, bIncludeFromChildActors=False)
        scale = self.size / (2 * xyz(box['BoxExtent']))
        rig.call(actor, 'SetActorScale3D', NewScale3D=vector(scale))
        actual = rig.call(actor, 'GetActorBounds', bOnlyCollidingComponents=True, bIncludeFromChildActors=False)
        np.testing.assert_allclose(2*xyz(actual['BoxExtent']), self.size, atol=.02)
        # Hide just this cube's render mesh. Its root still performs native swept collision.
        rig.request(f'vreflect {actor} set RootComponent.bHiddenInGame true')
        assert rig.prop(actor, 'RootComponent.bHiddenInGame') is True
        rig.call(actor, 'SetActorHiddenInGame', bNewHidden=True)
        rig.call(actor, 'SetActorHiddenInGame', bNewHidden=False)

    def pose(self):
        pos = self.rig.call(self.actor, 'K2_GetActorLocation')['ReturnValue']
        rot = self.rig.call(self.actor, 'K2_GetActorRotation')['ReturnValue']
        return xyz(pos), float(rot['Yaw'])

    def turn_clear(self, position, yaw, delta, *, translation=None):
        # UE only sweeps translation. Enclose the full short rotation in a padded midpoint box.
        pad = np.linalg.norm(self.size[:2]/2)*math.radians(abs(delta))/2
        half = self.size/2 + [pad, pad, 0]
        offset = [0, 0, .01] if translation is None else translation
        hit = self.rig.call('class:KismetSystemLibrary', 'BoxTraceSingleForObjects',
                            WorldContextObject=self.actor, Start=vector(position), End=vector(position+offset),
                            HalfSize=vector(half), Orientation=rotation(yaw+delta/2),
                            ObjectTypes=['ObjectTypeQuery1','ObjectTypeQuery2','ObjectTypeQuery3'],
                            bTraceComplex=False, ActorsToIgnore=[self.actor], **TRACE_DRAW)
        return not hit['ReturnValue']

    def bind_robot(self, sim, center, yaw, mount):
        rig, actor = self.rig, self.actor
        rig.call(actor,'K2_SetActorRotation',NewRotation=rotation(yaw),bTeleportPhysics=False)
        root = sim.robot_name
        sim.robot_name = actor
        base = sim.base_env
        base.agents[actor] = dict(base.agents[root])
        base.player_list[base.tracker_id] = actor
        # The camera mount command is relative to the resized cube root.
        self.root_scale = xyz(rig.call(actor, 'GetActorScale3D')['ReturnValue'])
        base.agents[actor]['relative_location'] = (np.asarray(mount)/self.root_scale).tolist()
        if not self.turn_clear(np.asarray(center),yaw,0.):
            raise RuntimeError('box body start overlaps a blocking body')
        if self.rig.request('vrun r.SetNearClipPlane 0.1').strip().lower()!='ok':
            raise RuntimeError('could not set the policy camera near plane')

    def advance_action(self, move, seconds):
        from rac_harness.baseline_contracts import UNREAL_CHARACTER_TURN_RATE_DEG_S
        raw_turn, forward = move
        ccw = -math.radians(raw_turn)*UNREAL_CHARACTER_TURN_RATE_DEG_S
        n = max(1,math.ceil(seconds/.1-1e-8),math.ceil(abs(forward)*seconds/10),
                math.ceil(abs(ccw)*seconds/10))
        for _ in range(n):
            status = self.step(forward,0.,ccw,seconds/n)
            self.window_hit |= status in ("blocked", "blocked_turn")

    def camera_clearance(self, measured):
        # At 90 degree HFOV a 0.1 cm near plane fits in a 1 cm optical-center inset.
        clearance = float(np.min(self.size/2-np.abs(measured)))
        if not np.isfinite(clearance) or clearance<1.:
            raise RuntimeError(f'box-mounted camera is outside the protected box inset: {clearance} cm')
        return clearance


class WheeledDrive(SweptBoxDrive):
    """Body velocities are cm/s forward, cm/s left and degrees/s counterclockwise."""
    def __init__(self, rig, actor, kind, model_dir, *, load_skin=True):
        if kind not in ('go2w', 'dingo_o'):
            raise ValueError('unknown wheeled platform')
        self.kind = kind
        model_dir = Path(model_dir)
        model = json.loads((model_dir/'model.json').read_text())
        self.pivots = model['pivots_cm']
        self.radii = model['wheel_radius_cm']
        self.angle = dict.fromkeys(self.pivots, 0.)
        self.wheels = {}
        self.rolling_centers = {}
        super().__init__(rig, actor, model['dimensions_cm'])
        basic = '/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial'

        # Wheel contact centers are needed even without rendering the meshes.
        self.rolling_centers = {key: np.array(center) for key,center in model.get('rolling_centers_cm', {}).items()}
        if not load_skin:
            if set(self.rolling_centers) != set(self.pivots):
                raise ValueError('missing calibrated wheel contact centers')
            return
        self.rolling_centers = {}
        rig.call('class:KismetSystemLibrary', 'LoadAsset_Blocking', Asset=basic)
        scale = xyz(rig.call(actor,'GetActorScale3D')['ReturnValue'])
        with np.load(model_dir/'geometry.npz', allow_pickle=False) as arrays:
            for section in model['sections']:
                i, group = section['index'], section['group']
                points = arrays[f'vertices_{i}']
                # The Go2-W tire is offset along its axle from the joint pivot.
                if group in self.pivots:
                    low, high = points[:, 1].min(), points[:, 1].max()
                    previous = self.rolling_centers.get(group, (low, high))
                    self.rolling_centers[group] = (min(low, previous[0]), max(high, previous[1]))
                for comp in add_mesh_section(rig, actor, [], points, arrays[f'faces_{i}'],
                                             arrays[f'normals_{i}'], section['color'], basic):
                    name = comp['name']
                    if group in self.wheels:
                        rig.call(name, 'K2_AttachToComponent', Parent=self.wheels[group]['path'],
                                 SocketName='None', LocationRule='SnapToTarget', RotationRule='SnapToTarget',
                                 ScaleRule='SnapToTarget', bWeldSimulatedBodies=False)
                    else:
                        rig.call(name, 'SetAbsolute', bNewAbsoluteLocation=False, bNewAbsoluteRotation=False,
                                 bNewAbsoluteScale=True)
                        rig.call(name, 'SetWorldScale3D', NewScale=vector([1, 1, 1]))
                        pivot = np.array(self.pivots.get(group, [0., 0., 0.]))
                        rig.call(name, 'K2_SetRelativeLocation', NewLocation=vector(pivot/scale),
                                 bSweep=False, bTeleport=True)
                        if group in self.pivots:
                            self.wheels[group] = comp
        assert set(self.wheels) == {'FL', 'FR', 'RL', 'RR'}
        self.rolling_centers = {key: np.array([self.pivots[key][0], self.pivots[key][1]+np.mean(bounds)])
                                for key, bounds in self.rolling_centers.items()}
        pos, _ = self.pose()
        for key, comp in self.wheels.items():
            wheel_pos = xyz(rig.call(comp['name'], 'K2_GetComponentLocation')['ReturnValue'])
            np.testing.assert_allclose(wheel_pos-pos, self.pivots[key], atol=.05)

    def step(self, forward, left, ccw, dt=.1):
        if not np.isfinite([forward,left,ccw,dt]).all() or not 0 < dt <= .1:
            raise ValueError('expected finite velocities and 0 < dt <= 0.1 s')
        if self.kind == 'go2w' and left:
            raise ValueError('Go2-W fixed-leg rolling does not support lateral velocity')
        if math.hypot(forward,left)*dt > 10 or abs(ccw)*dt > 10:
            raise ValueError('split travel over 10 cm or 10 degrees into smaller steps')
        before, yaw = self.pose()
        delta = -ccw*dt
        offset = axes(yaw+delta/2) @ np.array([forward, -left])*dt
        floor = before[2]-self.size[2]/2-.5
        # Flat-floor mode requires support at all four target wheel centers.
        for center in self.rolling_centers.values():
            x, y = before[:2]+offset+axes(yaw+delta)@center
            z = floor_z(self.rig, self.actor, x, y, floor)
            if z is None or abs(z-floor) > .5:
                return 'unsupported_floor'
        if not delta and not np.any(offset):
            return 'stationary'
        if delta:
            if not self.turn_clear(before, yaw, delta):
                return 'blocked_turn'
            self.rig.call(self.actor,'K2_SetActorRotation', NewRotation=rotation(yaw+delta), bTeleportPhysics=False)
        move = self.rig.call(self.actor,'K2_AddActorWorldOffset', DeltaLocation=vector([*offset,0]),
                             bSweep=True, bTeleport=False)
        after, actual_yaw = self.pose()
        dyaw = (actual_yaw-yaw+180)%360-180
        dx, dy = axes(yaw+dyaw/2).T @ (after[:2]-before[:2])
        radians = math.radians(dyaw)
        for key, comp in self.wheels.items():
            x, y = self.rolling_centers[key]
            travel = dx-y*radians
            if self.kind=='dingo_o':
                travel += (1 if key in ('FL','RR') else -1)*(dy+x*radians)
            self.angle[key] -= math.degrees(travel/self.radii[key])
            self.rig.call(comp['name'], 'K2_SetRelativeRotation',
                          NewRotation=rotation(pitch=self.angle[key]%360), bSweep=False, bTeleport=True)
        self.last_hit = move['SweepHitResult']
        return 'blocked' if self.last_hit['bBlockingHit'] else 'moved'


class EvaluationWheelDrive(WheeledDrive):
    """The swept UE box owns the calibrated camera and optional wheel meshes."""

    def __init__(self, sim, profile, start, yaw, *, load_skin):
        from rac_harness.robot_visuals import VisualRig
        rig = VisualRig(sim.api.client)
        model_dir = Path(profile['manifest']).parent
        dimensions = json.loads(Path(profile['manifest']).read_text())['dimensions_cm']
        actor, center, self.center_height = spawn_evaluation_box(sim, rig, dimensions, start)
        super().__init__(rig, actor, profile['kind'], model_dir, load_skin=load_skin)
        from rac_harness._runtime.unrealzoo.embodiment import embodiment_profile
        mount = embodiment_profile(profile['robot_type']).policy_camera_target_actor_local_cm
        self.bind_robot(sim, center, yaw, mount)
        for x,y in self.rolling_centers.values():
            xy = np.asarray(center[:2])+axes(yaw)@np.array([x,y])
            floor = center[2]-self.center_height
            z = floor_z(rig,actor,*xy,floor)
            if z is None or abs(z-floor)>.5:
                raise RuntimeError('wheeled start lacks support under a wheel')
