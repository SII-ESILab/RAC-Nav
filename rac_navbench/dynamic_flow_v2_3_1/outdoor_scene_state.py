"""Restore the measured door-open scene contract on the isolated Mixed worker."""
import json
import re
import time
from collections import Counter


SUBURB_DOORS = ('BP_Door_main23_18', 'BP_Door_main24', 'BP_Door_main25', 'BP_Door_main7_2')

# Explicitly measured route doors, including the user-approved City repair doors.
# The actor visibility setter removes the closed leaf from observations while actor
# collision removal makes the same doorway passable to Pawn-profile queries.
MINISET_ROUTE_DOORS = {
    # Training-map interactive door actors from the project Gym scene configs.
    # Apply the same model visibility/collision removal as the repaired test maps.
    'Medieval_Daytime': (
        'BP_Door10_282', 'BP_Door11', 'BP_Door2_1992', 'BP_Door3_4425',
        'BP_Door4_6228', 'BP_Door5_7471', 'BP_Door6_10259', 'BP_Door7_12672',
        'BP_Door8_14720', 'BP_Door9_16073', 'BP_Door_2160',
    ),
    'ParkingLot': ('BP_DoorEntrance_101', 'BP_DoorFire2_295', 'BP_DoorFire3_482', 'BP_DoorFire_70'),
    'ChineseWaterTown_Ver1': (),
    'Science_Fiction_valley_town': (),
    # This map uses standalone StaticMeshActor door assemblies. Blueprint-only
    # discovery misses them. House frames belong to the removable door model;
    # loghouse doorway walls, siding boards and garage buildings do not.
    'PostSoviet_Village': (),
    'ModularNeighborhood': (),
    'QA_Holding_Cells_A': (),
    'ModularVictorianCity': (
        'BB_Door_Var1_BP131', 'BB_Door_Var1_BP161', 'BB_Door_Var1_BP122',
        'VB01_Door_Var1_BP114', 'BB_Door_Var1_BP198', 'VB01_Door_Var1_BP151',
        'VB01_Door_Var1_BP156', 'BC_Door_Var2_BP214', 'BC_Door_Var2_BP207',
        'VB01_Door_Var3_BP57', 'BB_Door_Var1_BP157', 'BB_Door_Var1_BP212',
        'BB_Door_Var1_BP153', 'BB_Door_Var1_BP158',
        'VB13_Door_Var1_BP82', 'VB13_Door_Var1_BP81', 'BA_Door_Var3_BP13',
        'BC_Door_Var1_BP11', 'VB06_Door_BP35', 'VB06_Door_BP43',
        'BD_Door_Var1_BP', 'BC_Door_Var2_BP136', 'BA_Door_Var1_BP102',
        'BB_Door_Var1_BP126',
    ),
    'SuburbNeighborhood_Day_dooropen': (
        'BP_Door_garage2_5', 'BP_Door_garage3_5', 'BP_Door_garage4_9', 'BP_Door_garage_14',
        'BP_Door_main10', 'BP_Door_main11', 'BP_Door_main12', 'BP_Door_main13',
        'BP_Door_main14', 'BP_Door_main15', 'BP_Door_main16', 'BP_Door_main17',
        'BP_Door_main18', 'BP_Door_main19', 'BP_Door_main2', 'BP_Door_main20',
        'BP_Door_main21', 'BP_Door_main22', 'BP_Door_main23_18', 'BP_Door_main24',
        'BP_Door_main25', 'BP_Door_main26', 'BP_Door_main27', 'BP_Door_main3_2',
        'BP_Door_main4', 'BP_Door_main5', 'BP_Door_main6_5', 'BP_Door_main7_2',
        'BP_Door_main8_5', 'BP_Door_main9_2', 'BP_Door_main_1',
    ),
}

# These leaves are components of house actors, not independent door actors.
# Never disable or hide the house itself: its walls and floor remain physical.
SCIENCE_VALLEY_DOOR_OWNERS = (
    'BP_house10', 'BP_house2_6', 'BP_house4_2', 'BP_house6_2',
    'BP_house7_5', 'BP_house8_2', 'BP_House_3', 'BP_house11',
    'BP_house1_2', 'BP_house3_2', 'BP_house5_2', 'BP_house9_2',
)

CITY_DOOR_ACTOR_PATTERN = re.compile(r'(?:BA|BB|BC|BD|VB\d+)_Door(?:_.+)?')


def remove_science_valley_door_leaves(client):
    events = []
    for owner in SCIENCE_VALLEY_DOOR_OWNERS:
        def read(prop):
            return json.loads(client.request(f'vreflect {owner} get {prop}'))['value']
        enabled = bool(json.loads(client.request(f'vbp {owner} GetActorEnableCollision'))['ReturnValue'])
        hidden = bool(read('bHidden'))
        collision = 'SM_door_01.BodyInstance.CollisionEnabled'
        before = read(collision)
        client.request(f'vreflect {owner} set {collision} NoCollision')
        client.request(f'vreflect {owner} set SM_door_01.bHiddenInGame true')
        # Refresh component physics/render state, restoring the owner's state.
        client.request(f'vbp {owner} SetActorEnableCollision false')
        client.request(f'vbp {owner} SetActorEnableCollision {str(enabled).lower()}')
        client.request(f'vbp {owner} SetActorHiddenInGame true')
        client.request(f'vbp {owner} SetActorHiddenInGame {str(hidden).lower()}')
        after = read(collision)
        leaf_hidden = bool(read('SM_door_01.bHiddenInGame'))
        if after != 'NoCollision' or not leaf_hidden:
            raise RuntimeError(f'{owner}: science valley door leaf removal failed')
        events.append(dict(policy='science_valley_door_leaf_removed_v1',
                           map_id='Science_Fiction_valley_town', owner=owner,
                           component='SM_door_01', before_collision=before,
                           after_collision=after, hidden=leaf_hidden,
                           preserved_owner_hidden=hidden, preserved_owner_collision=enabled))
    return events


def ensure_science_valley_bridge_walkable(client):
    """Apply the user-approved 45-degree exception to this bridge only."""
    actor = 'SM_foot_bridge_Plane_128'
    body = 'StaticMeshComponent.BodyInstance'
    fields = {f'{body}.bOverrideWalkableSlopeOnInstance': 'true',
              f'{body}.WalkableSlopeOverride.WalkableSlopeBehavior': 'WalkableSlope_Increase',
              f'{body}.WalkableSlopeOverride.WalkableSlopeAngle': '45'}
    before = {field: json.loads(client.request(f'vreflect {actor} get {field}'))['value']
              for field in fields}
    for field, value in fields.items():
        client.request(f'vreflect {actor} set {field} {value}')
    after = {field: json.loads(client.request(f'vreflect {actor} get {field}'))['value']
             for field in fields}
    if (not after[f'{body}.bOverrideWalkableSlopeOnInstance']
            or after[f'{body}.WalkableSlopeOverride.WalkableSlopeBehavior'] != 'WalkableSlope_Increase'
            or abs(float(after[f'{body}.WalkableSlopeOverride.WalkableSlopeAngle']) - 45.) > 1e-5):
        raise RuntimeError(f'{actor}: approved local slope exception was not applied')
    return dict(policy='science_valley_single_bridge_slope45_approved_v1',
                map_id='Science_Fiction_valley_town', actor=actor,
                component='StaticMeshComponent', before=before, after=after,
                user_approved=True, scope='Only this bridge; character defaults remain unchanged')


def _map_id(map_reference):
    matches = [map_id for map_id in MINISET_ROUTE_DOORS if map_id in str(map_reference)]
    if len(matches) > 1:
        raise ValueError(f'ambiguous miniset map reference: {map_reference}')
    return matches[0] if matches else None


def remove_watertown_static_door_copies(client, actors):
    """Remove static copies hit at the child doors, preserving their house owners.

    Component names repeat between houses. Address properties through the exact
    owner, then refresh actor collision/render state without changing its state.
    Only centre-ray hits on the map's door mesh components are eligible.
    """
    commands=[]
    for actor in actors:
        bounds=json.loads(client.request(f'vreflect {actor} CALL_JSON GetActorBounds '
            '{"bOnlyCollidingComponents":false,"bIncludeFromChildActors":false}'))
        origin=bounds['Origin'];extent=bounds['BoxExtent']
        axis=min(('X','Y'),key=lambda k:extent[k]);start=dict(origin);end=dict(origin)
        start[axis]-=extent[axis]+5;end[axis]+=extent[axis]+5
        args=dict(WorldContextObject=actor,Start=start,End=end,ProfileName='Pawn',
                  bTraceComplex=False,ActorsToIgnore=[],DrawDebugType='None',bIgnoreSelf=True,
                  TraceColor=dict(R=0,G=0,B=0,A=0),TraceHitColor=dict(R=0,G=0,B=0,A=0),DrawTime=0)
        commands.append('vreflect class:KismetSystemLibrary CALL_JSON LineTraceSingleByProfile '
                        +json.dumps(args,separators=(',',':')))
    events=[]
    for _ in range(8):
        hits=[json.loads(client.request(command)) for command in commands]
        components={h['OutHit']['Component']['path'] for h in hits if h['ReturnValue']
                    and re.fullmatch(r'SM_[12]FDoor\d*',(h['OutHit'].get('Component') or {}).get('name',''))}
        if not components:return events
        owners={}
        for path in sorted(components):
            owner,component=path.split(':PersistentLevel.')[-1].split('.',1)
            if owner not in owners:
                owners[owner]=(bool(json.loads(client.request(f'vbp {owner} GetActorEnableCollision'))['ReturnValue']),
                               bool(json.loads(client.request(f'vreflect {owner} get bHidden'))['value']))
            prop=component+'.BodyInstance.CollisionEnabled'
            before=json.loads(client.request(f'vreflect {owner} get {prop}'))['value']
            client.request(f'vreflect {owner} set {prop} NoCollision')
            client.request(f'vreflect {owner} set {component}.bHiddenInGame true')
            after=json.loads(client.request(f'vreflect {owner} get {prop}'))['value']
            hidden=json.loads(client.request(f'vreflect {owner} get {component}.bHiddenInGame'))['value']
            if after!='NoCollision' or not hidden:raise RuntimeError(f'Door component state failed: {path}')
            events.append(dict(component_path=path,before_collision=before,after_collision=after,hidden=bool(hidden)))
        for owner,(enabled,hidden) in owners.items():
            client.request(f'vbp {owner} SetActorEnableCollision false')
            client.request(f'vbp {owner} SetActorEnableCollision '+str(enabled).lower())
            client.request(f'vbp {owner} SetActorHiddenInGame true')
            client.request(f'vbp {owner} SetActorHiddenInGame '+str(hidden).lower())
    raise RuntimeError('WaterTown door copies still block centre rays after eight layers')


def _city_door_batch(client, commands, *, chunk_size=64):
    """Amortize UnrealCV round trips without changing per-command ordering."""
    replies = []
    for offset in range(0, len(commands), chunk_size):
        chunk = commands[offset:offset + chunk_size]
        # City can still finish proxy annotation after UnrealCV starts listening.
        # The first marker must tolerate that one-time map-load tail.
        marker = client.request(f'vbatch{len(chunk)}', timeout=120)
        if str(marker).strip().lower() != 'ok':
            raise RuntimeError(f'City door batch marker failed: {marker!r}')
        response = client.request(chunk, timeout=120)
        if not isinstance(response, list) or len(response) != len(chunk):
            raise RuntimeError('City door batch returned an incomplete response list')
        if any(item is None or str(item).strip().lower().startswith('error')
               for item in response):
            raise RuntimeError('City door batch returned a command error')
        replies.extend(response)
    return replies


def ensure_miniset_route_doors_removed(client, map_reference, *, batched=False):
    """Remove registered door models from observations and Pawn collision."""
    map_id = _map_id(map_reference)
    if map_id is None:
        return []
    if map_id == 'Science_Fiction_valley_town':
        events = remove_science_valley_door_leaves(client)
        events.append(ensure_science_valley_bridge_walkable(client))
        return events

    def reflected_value(actor, prop):
        response = json.loads(client.request(f'vreflect {actor} get {prop}'))
        if 'value' not in response:
            raise RuntimeError(f'{actor}: cannot read {prop}: {response}')
        return response['value']

    def collision_enabled(actor):
        response = json.loads(client.request(f'vbp {actor} GetActorEnableCollision'))
        if 'ReturnValue' not in response:
            raise RuntimeError(f'{actor}: cannot read actor collision: {response}')
        return bool(response['ReturnValue'])

    actors = MINISET_ROUTE_DOORS[map_id]
    if map_id == 'ModularVictorianCity':
        # The route inventory is a lower bound. Native suffix replanning can
        # choose a valid detour through another street door, so remove every
        # packaged City door actor discovered in this runtime as well.
        discovered = [name for name in str(client.request('vget /objects')).split()
                      if CITY_DOOR_ACTOR_PATTERN.fullmatch(name)]
        actors = tuple(sorted(set(actors) | set(discovered)))
    if map_id in ('ModularNeighborhood', 'QA_Holding_Cells_A'):
        # Discover the packaged level's actual names; Track contains duplicated
        # entries and editor UAIDs that need not survive packaging.
        pattern = (r'BP_Door_(?:Inside|Outside)(?:_.*)?'
                   if map_id == 'ModularNeighborhood'
                   else r'BP_Door(?:Cell|Prison)(?:_?\d+)*')
        names = sorted(set(actor for actor in str(client.request('vget /objects')).split()
                           if re.fullmatch(pattern, actor)))
        if not names:
            raise RuntimeError(f'{map_id}: expected interactive door actors are missing')
        inventory = json.loads(client.request(
            'vreflect class:GameplayStatics CALL_JSON GetAllActorsOfClass '+
            json.dumps({'WorldContextObject': names[0], 'ActorClass': '/Script/Engine.Actor'},
                       separators=(',', ':'))))['OutActors']
        # Level instances reuse short names: 375 doors have 39 distinct names.
        # UnrealCV setters accept short names only. Rename duplicate instances
        # in this runtime, so every setter and readback targets one actor.
        counts = Counter(item['name'] for item in inventory
                         if re.fullmatch(pattern, item['name']))
        if not counts:
            raise RuntimeError(f'{map_id}: expected interactive door paths are missing')
        actors = []
        used_names = {item['name'] for item in inventory}
        serial = 0
        for name, count in sorted(counts.items()):
            if count == 1:
                actors.append(name)
                continue
            for _ in range(count):
                while True:
                    alias = (f'BP_Door_Inside_RuntimeRemoval_{serial:04d}'
                             if map_id == 'ModularNeighborhood'
                             else f'BP_DoorCell_{900000+serial}')
                    serial += 1
                    if alias not in used_names:
                        break
                response = client.request(f'vset /object/{name}/name {alias}')
                if str(response).strip() != 'ok':
                    raise RuntimeError(f'{map_id}: door instance rename failed: {response}')
                used_names.add(alias)
                actors.append(alias)
    if map_id == 'ChineseWaterTown_Ver1':
        # Child door leaves only: never hide their parent house blueprints.
        pattern = r'ChildActor\d*_GEN_VARIABLE_BP_[12]FDoor_C_CAT_\d+'
        actors = sorted(actor for actor in str(client.request('vget /objects')).split()
                        if re.fullmatch(pattern, actor))
        if not actors:
            raise RuntimeError('ChineseWaterTown_Ver1: expected child door leaves are missing')
    if map_id == 'PostSoviet_Village':
        pattern = (r'(?:SM_DoorHouse\d+(?:_Doorframe\d*)?|'
                   r'SM_Garage01_Door(?:BigLeft|Small)|SM_KioskDoor\d*|SM_OuthouseDoor\d*)'
                   r'(?:_?\d+)*')
        actors = sorted(actor for actor in str(client.request('vget /objects')).split()
                        if re.fullmatch(pattern, actor))
        if not actors:
            raise RuntimeError('PostSoviet_Village: no expected house door leaves found')
    if map_id == 'ModularVictorianCity' and batched:
        before_commands = [command for actor in actors for command in (
            f'vreflect {actor} get bHidden',
            f'vbp {actor} GetActorEnableCollision')]
        before = _city_door_batch(client, before_commands)
        initial = [
            (bool(json.loads(before[2 * index])['value']),
             bool(json.loads(before[2 * index + 1])['ReturnValue']))
            for index in range(len(actors))
        ]
        commands = [command for actor, (hidden, _) in zip(actors, initial)
                    for command in (([f'vbp {actor} SetActorHiddenInGame false']
                                     if hidden else []) + [
                        f'vbp {actor} SetActorHiddenInGame true',
                        f'vbp {actor} SetActorEnableCollision false'])]
        applied = _city_door_batch(client, commands)
        after = _city_door_batch(client, before_commands)
        events = []
        cursor = 0
        for index, (actor, (was_hidden, was_colliding)) in enumerate(zip(actors, initial)):
            if was_hidden:
                cursor += 1
            hide_response, collision_response = applied[cursor:cursor + 2]
            cursor += 2
            now_hidden = bool(json.loads(after[2 * index])['value'])
            now_colliding = bool(json.loads(after[2 * index + 1])['ReturnValue'])
            if not now_hidden or now_colliding:
                raise RuntimeError(f'{actor}: miniset door removal was not verified')
            events.append(dict(policy='miniset_route_door_removed_v1', map_id=map_id,
                               actor=actor, before_hidden=was_hidden,
                               before_collision_enabled=was_colliding,
                               hide_response=hide_response,
                               visibility_method='SetActorHiddenInGame',
                               collision_response=collision_response,
                               after_hidden=now_hidden,
                               after_collision_enabled=now_colliding))
        return events
    events = []
    for actor in actors:
        event = {
            'policy': ('all_post_soviet_door_models_removed_v2'
                       if map_id == 'PostSoviet_Village' else 'miniset_route_door_removed_v1'),
            'map_id': map_id,
            'actor': actor,
            'before_hidden': bool(reflected_value(actor, 'bHidden')),
            'before_collision_enabled': collision_enabled(actor),
        }
        if event['before_hidden']:
            client.request(f'vbp {actor} SetActorHiddenInGame false')
        event['hide_response'] = client.request(f'vbp {actor} SetActorHiddenInGame true')
        event['visibility_method'] = 'SetActorHiddenInGame'
        event['collision_response'] = client.request(f'vbp {actor} SetActorEnableCollision false')
        event['after_hidden'] = bool(reflected_value(actor, 'bHidden'))
        event['after_collision_enabled'] = collision_enabled(actor)
        if not event['after_hidden'] or event['after_collision_enabled']:
            raise RuntimeError(f'{actor}: miniset door removal was not verified')
        events.append(event)
    if map_id == 'ChineseWaterTown_Ver1' and events:
        events[0]['static_door_component_removals']=remove_watertown_static_door_copies(client,actors)
    return events


def ensure_suburb_doors_open(api, sleep=time.sleep):
    events = []
    def read(actor, prop):
        return json.loads(api.client.request(f'vreflect {actor} get {prop}'))['value']
    for actor in SUBURB_DOORS:
        before = read(actor, 'Door_mesh.RelativeRotation')
        event = dict(actor=actor, before_rotation=before, actions=[])
        if abs(before['Yaw']) < 80:
            if read(actor, 'Locked'):
                raise RuntimeError(f'{actor}: expected unlocked door')
            # v3.1 starts with DoorClosed=False but the physical mesh at 0 deg.
            # Use the real Blueprint animation and verify the physical result.
            for _ in range(2):
                event['actions'].append(api.client.request(f'vbp {actor} OpenClose'))
                sleep(2)
                if abs(read(actor, 'Door_mesh.RelativeRotation')['Yaw']) >= 80:
                    break
        event['after_rotation'] = read(actor, 'Door_mesh.RelativeRotation')
        if abs(event['after_rotation']['Yaw']) < 80:
            raise RuntimeError(f'{actor}: physical door did not open')
        # The Blueprint overlap handler otherwise closes the already-open door
        # when a pawn approaches it. Keep the door-open map state stable while
        # retaining its physical collision shape.
        event['overlap_setup'] = api.client.request(f'vreflect {actor} set Door_mesh.bGenerateOverlapEvents false')
        event['overlap_events'] = read(actor, 'Door_mesh.bGenerateOverlapEvents')
        if event['overlap_events']:
            raise RuntimeError(f'{actor}: door overlap automation remains enabled')
        event['collision'] = api.client.request(f'vbp {actor} GetActorEnableCollision')
        events.append(event)
    return events
