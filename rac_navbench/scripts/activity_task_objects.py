"""Existing conditioned-action objects adapted to a full fixed-clock task."""
import json
import math
import time
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace
import numpy as np

from rac_navbench.scripts.world_control import paused_world, request_explicit_vbatch
from rac_harness.simulation.envs.dynamic_clock import make_explicit_vbatch_request, UESingleTimerMotionClock


def fit_seated_scene(rig, case, actor, replay, *, actor_index=0, fit_chair=True, fixed_calibration=False):
    """Disable standing ground correction for this seated-only review, then fit its chair."""
    def prop(field):return json.loads(rig.request(f'vreflect {actor} get {field}'))['value']
    def chair_yaw(points):
        right=points['thigh_r'][:2]-points['thigh_l'][:2]
        if np.linalg.norm(right)<5.:raise RuntimeError('Seated hip markers do not resolve a facing direction')
        return math.degrees(math.atan2(-right[0],right[1]))-90.
    mesh=prop('Mesh'); owner=mesh['path'].rsplit('.',1)[0]
    rig.call(actor,'SetActorTickEnabled',bEnabled=True)
    rig.request(f'vreflect {actor} set Mesh.VisibilityBasedAnimTickOption AlwaysTickPoseAndRefreshBones')
    rig.request(f'vreflect {actor} set bUseControllerRotationYaw false')
    rig.request(f'vreflect {actor} set CharacterMovement.bOrientRotationToMovement false')
    root_before=rig.request(f'vget /object/{actor}/location')
    fields=['CapsuleComponent.CapsuleRadius','CapsuleComponent.CapsuleHalfHeight',
            'CapsuleComponent.BodyInstance.CollisionEnabled']
    collision_before={f:prop(f) for f in fields}
    xyz=np.fromstring(root_before,sep=' ')
    args=dict(WorldContextObject=owner,Start=dict(X=xyz[0],Y=xyz[1],Z=xyz[2]-80.),
        End=dict(X=xyz[0],Y=xyz[1],Z=xyz[2]-150.),TraceChannel='TraceTypeQuery1',
        bTraceComplex=True,ActorsToIgnore=[owner],DrawDebugType='None',bIgnoreSelf=True,
        TraceColor=dict(R=0,G=0,B=0,A=1),TraceHitColor=dict(R=0,G=0,B=0,A=1),DrawTime=0.)
    hit=rig.call('class:KismetSystemLibrary','LineTraceSingle',**args)['OutHit']
    if hit['bStartPenetrating'] or actor in hit['Component']['path']:
        raise RuntimeError('Cannot identify the floor below the seated actor')
    floor_z=hit['ImpactPoint']['Z']
    if fixed_calibration:
        # Bone sampling must warm at the authored yaw, not a controller's setup yaw.
        rig.request(f'vset /object/{actor}/rotation 0 {case["actors"][0]["motion"]["yaw_deg"][0]} 0')
    # Legacy frozen fixtures retain their original sampling procedure.
    context = UESingleTimerMotionClock(rig.client, actor) if fixed_calibration else nullcontext()
    with context as clock:
        commands,states=replay.prepare(0.,[True]*len(replay.actors))
        replies=request_explicit_vbatch(rig.client,commands) if commands else []
        replay.record(states,commands,replies,step=-1,timestamp_s=0.)
        hold=replay.holds[actor_index]
        markers={}
        for bone in ['pelvis','thigh_l','thigh_r','foot_l','foot_r']:
            marker=actor+'_Seat_'+bone
            rig.attach(actor,marker,'/Engine/BasicShapes/Cube.Cube',bone,[0,0,0],[0,0,0],.001)
            rig.call(marker,'SetActorHiddenInGame',bNewHidden=True);markers[bone]=marker
        if fixed_calibration:
            clock.advance(2.)  # Complete the montage's blend-in before seeking.
            rig.call(hold['animation_instance']['name'], 'Montage_SetPosition',
                     Montage=hold['montage']['path'], NewPosition=2.)
            clock.advance(1./30.)
            rig.request(f'vset /object/{actor}/rotation 0 {case["actors"][0]["motion"]["yaw_deg"][0]} 0')
        else:
            begin=float(rig.call(actor,'GetGameTimeSinceCreation')['ReturnValue'])
            deadline=time.monotonic()+60.
            while float(rig.call(actor,'GetGameTimeSinceCreation')['ReturnValue'])<begin+2.:
                if time.monotonic()>deadline:raise TimeoutError('Seated preparation clock did not advance')
                rig.request(f'vset /object/{actor}/rotation 0 {case["actors"][0]["motion"]["yaw_deg"][0]} 0')
                time.sleep(.05)
        points={bone:np.fromstring(v,sep=' ') for bone,v in zip(markers,
            request_explicit_vbatch(rig.client,[f'vget /object/{n}/location' for n in markers.values()]))}
        if not fit_chair:
            # Pin the pose to the frozen chair; standing turn-in-place state must not rotate seated hips.
            bias=(replay.seated_yaw_bias[actor_index]+case['supports'][0].get('yaw',0.)-chair_yaw(points)+180.)%360.-180.
            replay.seated_yaw_bias[actor_index]=bias
            rig.request(f'vreflect {actor} set Mesh.AnimScriptInstance.AnimGraphNode_RotateRootBone.YawScaleBiasClamp.Bias {bias}')
            if fixed_calibration:
                clock.advance(1./30.)
            else:
                begin=float(rig.call(actor,'GetGameTimeSinceCreation')['ReturnValue'])
                deadline=time.monotonic()+2.
                while float(rig.call(actor,'GetGameTimeSinceCreation')['ReturnValue'])<begin+1./30.:
                    if time.monotonic()>deadline:raise TimeoutError('Seated yaw correction did not advance')
                    time.sleep(.01)
            points={bone:np.fromstring(v,sep=' ') for bone,v in zip(markers,
                request_explicit_vbatch(rig.client,[f'vget /object/{n}/location' for n in markers.values()]))}
    yaw=chair_yaw(points)
    # This chair's back is local -Y; its forward direction is local +Y.
    support=case['supports'][0]
    chair=case['id']+'_Support_0'
    if fit_chair:
        support['xyz'][:2]=points['pelvis'][:2].tolist();support['xyz'][2]=floor_z;support['yaw']=yaw
        with paused_world(rig):
            rig.request(f'vset /object/{chair}/location '+' '.join(f'{v:.6f}' for v in support['xyz']))
            rig.request(f'vset /object/{chair}/rotation 0 {yaw} 0')
    elif (np.linalg.norm(np.asarray(support['xyz'][:2])-points['pelvis'][:2])>5.
          or abs(support['xyz'][2]-floor_z)>.5 or abs((support.get('yaw',0.)-yaw+180.)%360.-180.)>5.):
        raise RuntimeError('Frozen chair does not match seated calibration: '+json.dumps(dict(
            frozen=support, measured_pelvis_cm=points['pelvis'].tolist(),
            measured_floor_z_cm=floor_z, measured_chair_yaw_deg=yaw,
            seated_yaw_bias_deg=replay.seated_yaw_bias[actor_index])))
    if root_before!=rig.request(f'vget /object/{actor}/location') or collision_before!={f:prop(f) for f in fields}:
        raise RuntimeError('Seated fitting changed the actor root or collision capsule')
    if not rig.call(chair,'GetActorEnableCollision')['ReturnValue']:
        raise RuntimeError('Seated fitting disabled chair collision')
    return dict(floor_z_cm=floor_z,restorable_locomotion_fields=replay.seated_controls[actor_index],chair=support,
        seated_yaw_bias_deg=replay.seated_yaw_bias[actor_index],
        **hold,
        bones_cm={k:v.tolist() for k,v in points.items()},collision_unchanged=True,
        visual_contact_review='pending',human_validated=False),markers


def fit_fixture_floor(rig, case, actor, supports):
    """Translate a fixture group to the measured floor, retaining object offsets."""
    expected=float(actor['spawn'][2])-96.
    xyz=case['supports'][0]['xyz']
    names=list(rig.owned)
    batch=make_explicit_vbatch_request(SimpleNamespace(client=rig.client))
    queries=[f'vreflect {n} CALL_JSON GetActorEnableCollision {{}}' for n in names]
    def flags():return [json.loads(v)['ReturnValue'] for v in batch(queries)]
    def collision_commands(enabled, selected):
        return [f'vreflect {n} CALL_JSON SetActorEnableCollision '+json.dumps(dict(bNewActorEnableCollision=enabled),separators=(',',':')) for n in selected]
    with paused_world(rig):
        before=flags()
        if len(before)!=len(names) or any(type(v) is not bool for v in before):
            raise RuntimeError('Cannot preserve owned collision flags for floor query')
        enabled=[n for n,value in zip(names,before) if value]
        try:
            if enabled:batch(collision_commands(False,enabled))
            # Packaged CALL_JSON object-array exclusions are unreliable; query with owned colliders disabled only while paused.
            result=rig.call('class:KismetSystemLibrary','LineTraceSingle',WorldContextObject=supports[0],
                Start=dict(X=xyz[0],Y=xyz[1],Z=expected+150.),End=dict(X=xyz[0],Y=xyz[1],Z=expected-150.),
                TraceChannel='TraceTypeQuery1',bTraceComplex=True,ActorsToIgnore=[],
                DrawDebugType='None',bIgnoreSelf=True,TraceColor=dict(R=0,G=0,B=0,A=1),
                TraceHitColor=dict(R=0,G=0,B=0,A=1),DrawTime=0.)
        finally:
            if enabled:batch(collision_commands(True,enabled))
            if flags()!=before:raise RuntimeError('Owned collision flags were not restored')
    hit=result['OutHit']
    component_path=hit.get('Component',{}).get('path','')
    if any('.'+name+'.' in component_path for name in names):
        raise RuntimeError('Fixture floor trace hit an excluded actor')
    if not result['ReturnValue'] or hit['bStartPenetrating'] or hit['ImpactNormal']['Z']<.95:
        raise RuntimeError('Fixture has no measured nearly level floor')
    floor=float(hit['ImpactPoint']['Z'])
    if abs(floor-expected)>8.:
        raise RuntimeError('Fixture support is not on the activity floor; choose another site')
    with paused_world(rig):
        for spec,name in zip(case['supports'],supports):
            spec['xyz'][2]+=floor-expected
            rig.request(f'vset /object/{name}/location '+' '.join(f'{v:.6f}' for v in spec['xyz']))
    return dict(floor_z_cm=floor,estimated_floor_z_cm=expected,normal=hit['ImpactNormal'],
                component_path=component_path,owned_collision_flags_restored=True)


def prepare_objects(rig, episode, names, replay):
    records = []
    people = {a['id']: (i, a, name) for i, (a, name) in enumerate(zip(episode['dynamic_agents'], names))}
    for site in episode.get('activity_object_sites', []):
        if type(site.get('fixed_seated_calibration', False)) is not bool:
            raise ValueError('fixed_seated_calibration must be boolean')
        owner = people.get(site['actor_id'])
        index, actor, name = owner if owner else (None, None, site['actor_id'])
        prefix = site['actor_id']
        case = dict(id=prefix, actors=[actor], supports=site['supports'])
        supports = []
        if site['supports'] and not site.get('fixtures_frozen') and not owner:
            raise ValueError('Calibrate High furniture before executing a reduced population')
        with paused_world(rig):
            if site.get('seated_pose') and owner:
                # Freeze before furniture appears, so the capsule cannot be lifted onto the chair.
                rig.request(f'vreflect {name} set CharacterMovement.MovementMode MOVE_None')
                rig.request(f'vset /object/{name}/location '+' '.join(f'{v:.6f}' for v in actor['spawn']))
            for number, support in enumerate(case['supports']):
                obj = rig.spawn(support['asset'], prefix+f'_Support_{number}', [0, 0, -10000])
                rig.transform(obj, [0, 0, 0], [0, 0, 0], support.get('scale', 1.))
                rig.request(f'vset /object/{obj}/location '+' '.join(f'{v:.6f}' for v in support['xyz']))
                rig.request(f'vset /object/{obj}/rotation 0 {support.get("yaw", 0)} 0')
                supports.append(obj)
        record = dict(actor_id=site['actor_id'], objects=supports, human_validated=False)
        if supports and not site.get('fixtures_frozen'):
            record['floor_fit']=fit_fixture_floor(rig,case,actor,supports)
        for number, support in enumerate(case['supports']):
            if 'on_support_index' in support:
                parent = support['on_support_index']
                if type(parent) is not int or not 0 <= parent < number:
                    raise ValueError('support must refer to an earlier fixture')
                support['xyz'] = rig.place_on_support(supports[number], supports[parent])
        if site.get('seated_pose') and owner:
            record['seated_fit'], _ = fit_seated_scene(rig, case, name, replay, actor_index=index,
                                                      fit_chair=not site.get('fixtures_frozen',False),
                                                      fixed_calibration=site.get('fixed_seated_calibration',False))
        if site.get('pickup_support_index') is not None and owner:
            target = site['pickup_support_index']
            if type(target) is not int or not 0 <= target < len(supports):
                raise ValueError('pickup object missing')
            record.update(object=supports[target], actor_name=name, attached=False, markers={})
            for hand in ['hand_l', 'hand_r']:
                marker = name+'_'+hand+'_Marker'
                rig.attach(name, marker, '/Engine/BasicShapes/Cube.Cube', hand, [0, 0, 0], [0, 0, 0], .001)
                rig.call(marker, 'SetActorHiddenInGame', bNewHidden=True)
                record['markers'][hand] = marker
        record['fixtures'] = case['supports']
        records.append(record)
    return records


def prepare_world_objects(rig, world, names, replay):
    """Reuse prepared source fixtures with the sampled world's actor identities."""
    sites = world.get('activity_object_sites', [])
    if not sites:
        return [], []
    if any(site['supports'] and not site.get('fixtures_frozen') for site in sites):
        raise ValueError('frozen world requires natively fitted activity furniture')
    actors = deepcopy([dict(a, id=a['source_actor_id'], spawn=a['source_motion']['points_cm'][0],
                            motion=a['source_motion']) for a in world['actors']])
    records = prepare_objects(rig, dict(dynamic_agents=actors, activity_object_sites=deepcopy(sites)),
                              names, replay)
    return records, actors


def update_objects(rig, records, states, actors, now):
    by_id = {a['id']: s for a, s in zip(actors, states)}
    events = []
    for record in records:
        state = by_id.get(record['actor_id'])
        if state is None:continue
        if 'markers' not in record or record['attached'] or state.get('animation') not in {'PickUp', 'PickedUp'}:
            continue
        obj = record['object']
        position = np.fromstring(rig.request(f'vget /object/{obj}/location'), sep=' ')
        distances = {hand: float(np.linalg.norm(np.fromstring(rig.request(f'vget /object/{marker}/location'), sep=' ')-position))
                     for hand, marker in record['markers'].items()}
        hand = min(distances, key=distances.get)
        if distances[hand] < 22.:
            mesh = json.loads(rig.request(f'vreflect {record["actor_name"]} get Mesh'))['value']['path']
            rig.call(obj, 'SetActorEnableCollision', bNewActorEnableCollision=False)
            rig.call(obj, 'K2_AttachToComponent', Parent=mesh, SocketName=hand,
                     LocationRule='KeepWorld', RotationRule='KeepWorld', ScaleRule='KeepWorld', bWeldSimulatedBodies=False)
            record['attached'] = True
        events.append(dict(time_s=now, actor_id=record['actor_id'], distance_cm=distances[hand], attached=record['attached']))
    return events
