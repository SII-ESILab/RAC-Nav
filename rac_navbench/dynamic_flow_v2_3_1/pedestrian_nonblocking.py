"""Opt-in movement filtering for independently evaluated pedestrian candidates."""
import json


def configure_pedestrian_nonblocking(client, pedestrian_names):
    """Ignore only peer movement sweeps; keep collision response channels intact.

    Call after all pedestrians have spawned, before starting their motion.
    Robot and static-world responses remain unchanged. This does not alter
    explicit collision queries or grant native qualification to an episode.
    """
    names = list(pedestrian_names)
    if len(set(names)) != len(names):
        raise ValueError('Duplicate pedestrian identity')

    def read(name, field):
        return json.loads(client.request(f'vreflect {name} get {field}', timeout=20))['value']

    paths = {name: read(name, 'CapsuleComponent')['path'].rsplit('.', 1)[0] for name in names}
    if len(set(paths.values())) != len(paths):
        raise ValueError('Pedestrians resolved to duplicate native actors')
    records = []
    for name in names:
        original = read(name, 'CapsuleComponent.MoveIgnoreActors')
        response = read(name, 'CapsuleComponent.BodyInstance.CollisionResponses')
        expected = list(dict.fromkeys([x['path'] for x in original]
                                     + [paths[x] for x in names if x != name]))
        value = '(' + ','.join(json.dumps(x) for x in expected) + ')'
        json.loads(client.request(f'vreflect {name} set CapsuleComponent.MoveIgnoreActors {value}', timeout=20))
        actual = read(name, 'CapsuleComponent.MoveIgnoreActors')
        if {x['path'] for x in actual} != set(expected):
            raise RuntimeError(f'Pedestrian movement filter readback failed: {name}')
        if read(name, 'CapsuleComponent.BodyInstance.CollisionResponses') != response:
            raise RuntimeError(f'Collision response changed: {name}')
        records.append({'actor': name, 'original_ignored': original,
                        'ignored': actual, 'collision_responses': response})
    return {'mode': 'mutual_capsule_movement_ignore', 'actors': records}
