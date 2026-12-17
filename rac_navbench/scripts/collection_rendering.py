"""Map-specific render corrections for native RGB-D collection."""
from pathlib import Path
import json
import re
import time

import numpy as np


DISPLAY_RGB_MAPS = frozenset({
    'Demonstration_Cave', 'EF_Grounds', 'Hangar', 'Medieval_Castle', 'Medieval_Daytime',
    'MiddleEast', 'ParkingLot', 'Real_Landscape', 'TemplePlaza',
})
FOG_DISABLED_MAPS = frozenset({
    'EF_Grounds', 'Hangar', 'Medieval_Castle', 'ParkingLot',
    'Real_Landscape', 'TemplePlaza',
})


def _map_render_settings(rig, map_id):
    """Disable fog on selected maps; retain ParkingLot's existing FXAA setting.

    Console settings belong to an engine instance. Save the original values on
    its client and restore them if that same client is used for another map.
    """
    owner = getattr(rig, 'client', rig)
    previous = getattr(owner, '_collection_map_render_settings', None)
    variables = {'r.Fog': 0} if map_id in FOG_DISABLED_MAPS else {}
    if map_id == 'ParkingLot':
        variables['r.AntiAliasingMethod'] = 1
    label = 'ParkingLot' if map_id == 'ParkingLot' else 'Collection'

    def query(variable):
        actual = json.loads(rig.request(
            'vreflect class:KismetSystemLibrary CALL_JSON GetConsoleVariableIntValue '
            + json.dumps({'VariableName': variable}, separators=(',', ':'))))['ReturnValue']
        if type(actual) is not int:
            raise RuntimeError(label+' render setting readback is not an integer: '+variable)
        return actual

    if previous is not None:
        for variable, value in list(previous.items()):
            if variable not in variables:
                rig.request(f'vrun {variable} {value}')
                if query(variable) != value:
                    raise RuntimeError(label+' render setting restoration failed: '+variable)
                del previous[variable]
    if not variables:
        if previous is not None:
            delattr(owner, '_collection_map_render_settings')
        return None
    if previous is None:
        previous = {}
        owner._collection_map_render_settings = previous
    for variable, value in variables.items():
        if variable not in previous:
            previous[variable] = query(variable)
        rig.request(f'vrun {variable} {value}')
        if query(variable) != value:
            raise RuntimeError(label+' render setting was not applied: '+variable)
    return dict(settings=variables, previous_settings=dict(previous),
                readback_verified=True)


def configure_collection_rgb(rig, map_id, camera_id):
    """Use display-referred RGB and a complete sensor exposure configuration.

    Old HDR scene-color captures bypassed tone mapping when copied to BGRA8.
    Merely clearing an authored exposure bias is also invalid for maps using
    manual exposure. Configure the method, limits and bias together, leaving
    world lights, geometry and the depth sensor untouched. This correction is
    scoped to the audited maps; other collection maps retain their rendering.
    """
    if map_id not in DISPLAY_RGB_MAPS:
        _map_render_settings(rig, map_id)
        return None
    registry = json.loads(rig.request('vget /cameras/ids'))
    matches = [row for row in registry if str(camera_id) in
               [str(row[key]) for key in ('cid', 'CID', 'camera_id', 'id') if key in row]]
    if len(matches) != 1 or not matches[0].get('actor_name'):
        raise RuntimeError('Collection RGB camera identity is ambiguous')
    actor = matches[0]['actor_name']
    prefix = 'FusionCamSensor.LitCamSensor.'
    def read(field):
        return json.loads(rig.request(f'vreflect {actor} get {prefix}{field}'))['value']
    before = read('CaptureSource')
    for command in (
        f'vset /camera/{camera_id}/lit_source ldr',
        f'vset /camera/{camera_id}/exposure_method histogram',
        f'vset /camera/{camera_id}/auto_brightness -10 20',
        f'vset /camera/{camera_id}/exposure_bias 0',
        f'vset /camera/{camera_id}/auto_speed 100 100',
        f'vset /camera/{camera_id}/physical_exposure 0',
    ):
        rig.request(command)
    # Preserve the sharp, unblurred sensor image when enabling final-color
    # processing; authored cinematic lens effects are not sensor lighting.
    render_settings = {}
    for variable in ('r.MotionBlurQuality', 'r.DepthOfFieldQuality',
                     'r.BloomQuality', 'r.LensFlareQuality', 'r.SceneColorFringeQuality'):
        rig.request(f'vrun {variable} 0')
        actual = json.loads(rig.request(
            'vreflect class:KismetSystemLibrary CALL_JSON GetConsoleVariableIntValue '
            + json.dumps({'VariableName': variable}, separators=(',', ':'))))['ReturnValue']
        if type(actual) is not int or actual != 0:
            raise RuntimeError('Collection RGB render setting was not applied: '+variable)
        render_settings[variable] = actual
    source = read('CaptureSource')
    settings = read('PostProcessSettings')
    expected = {
        'bOverride_AutoExposureMethod': True, 'AutoExposureMethod': 'AEM_Histogram',
        'bOverride_AutoExposureMinBrightness': True, 'AutoExposureMinBrightness': -10,
        'bOverride_AutoExposureMaxBrightness': True, 'AutoExposureMaxBrightness': 20,
        'bOverride_AutoExposureBias': True, 'AutoExposureBias': 0,
        'bOverride_AutoExposureSpeedDown': True, 'AutoExposureSpeedDown': 100,
        'bOverride_AutoExposureSpeedUp': True, 'AutoExposureSpeedUp': 100,
        'bOverride_AutoExposureApplyPhysicalCameraExposure': True,
        'AutoExposureApplyPhysicalCameraExposure': False,
    }
    if source != 'SCS_FinalColorLDR' or any(
            type(settings.get(key)) is not type(value) or settings[key] != value
            for key, value in expected.items()):
        raise RuntimeError('Collection RGB color/exposure readback differs from the requested settings')
    map_rendering = _map_render_settings(rig, map_id)
    parkinglot = map_rendering if map_id == 'ParkingLot' else None
    return dict(policy=('display_rgb_parkinglot_fog_fxaa_v2' if parkinglot else
                        'display_rgb_fog_disabled_v3' if map_rendering else
                        'display_rgb_histogram_v1'), camera_id=str(camera_id),
                previous_capture_source=before, capture_source=source,
                settings=expected, render_settings=render_settings,
                **({'parkinglot_rendering': parkinglot} if parkinglot else {}),
                **({'fog_rendering': map_rendering} if map_rendering and not parkinglot else {}),
                readback_verified=True)


def configure_forest_ambient_occlusion(rig, map_id, log_path, *, timeout_s=5.):
    """Remove the Forest near-camera DFAO artifact, keeping normal shadows.

    A generic UnrealCV ``ok`` cannot verify a console variable. Require a
    fresh console-query readback from this instance's own log before capture.
    Other maps retain their existing rendering settings.
    """
    if map_id != 'StonePineForest':
        return None
    log_path = Path(log_path)
    offset = log_path.stat().st_size
    rig.request('vrun r.DistanceFieldAO 0')
    deadline = time.monotonic() + timeout_s
    while True:
        rig.request('vrun r.DistanceFieldAO')
        with log_path.open('rb') as stream:
            stream.seek(offset)
            fresh = stream.read().decode(errors='replace')
        values = re.findall(r'r\.DistanceFieldAO\s*=\s*"([01])"[^\n]*LastSetBy:', fresh)
        if values and values[-1] == '0':
            return dict(policy='forest_distance_field_ao_disabled_v1',
                        variable='r.DistanceFieldAO', value=0,
                        readback_verified=True, regular_shadows_retained=True)
        if time.monotonic() >= deadline:
            raise RuntimeError('Forest distance-field ambient occlusion correction was not applied')
        time.sleep(.1)


CITY_NOON_TIMELINE_MINUTE = 720.

def _rotation_numbers(raw):
    return [float(x) for x in re.findall(r"[-+]?(?:\d*\.)?\d+(?:[eE][-+]?\d+)?", raw)]

def _city_light_rotation(rig) -> np.ndarray:
    return np.asarray(_rotation_numbers(rig.request('vget /object/DirectionalLight_0/rotation')), float)


def _city_timeline_value(rig, field: str) -> float:
    raw = rig.request(f'vreflect Sky_Sphere_BP_2 get Timeline_0.TheTimeline.{field}')
    return float(json.loads(raw)['value'])


def fix_city_noon(rig, map_id: str) -> dict | None:
    if map_id != 'ModularVictorianCity':
        return None
    # This packaged City blueprint owns a 1440-minute day/night Timeline. Its
    # component advances independently of the actor tick, and overwrites any
    # direct DirectionalLight rotation. Freeze the actual clock at 12:00.
    length = _city_timeline_value(rig, 'Length')
    if abs(length - 1440.) > .01:
        raise RuntimeError(f'City day/night Timeline length changed: {length}')
    before_minute = _city_timeline_value(rig, 'position')
    rig.request('vreflect Sky_Sphere_BP_2 set Timeline_0.TheTimeline.PlayRate 0')
    rig.request(f'vreflect Sky_Sphere_BP_2 set Timeline_0.TheTimeline.position '
                f'{CITY_NOON_TIMELINE_MINUTE:g}')
    # Let the blueprint evaluate its Sun Position track at minute 720, then
    # refresh the linked sky/light materials from that track.
    time.sleep(.2)
    rig.request('vbp Sky_Sphere_BP_2 UpdateSunDirection')
    minute = _city_timeline_value(rig, 'position')
    rate = _city_timeline_value(rig, 'PlayRate')
    rotation = _city_light_rotation(rig)
    if abs(minute - CITY_NOON_TIMELINE_MINUTE) > .01 or abs(rate) > 1e-6 or len(rotation) != 3:
        raise RuntimeError(f'City noon clock setup failed: minute={minute}, rate={rate}')
    return {'policy': 'city_sky_sphere_timeline_fixed_1200_v1',
            'sky_actor': 'Sky_Sphere_BP_2', 'light_actor': 'DirectionalLight_0',
            'timeline_length_minutes': length, 'before_minute': before_minute,
            'fixed_minute': minute, 'play_rate': rate,
            'fixed_rotation_deg': rotation.tolist()}


def verify_city_noon(rig, lighting: dict | None) -> None:
    if lighting is None:
        return
    minute = _city_timeline_value(rig, 'position')
    rate = _city_timeline_value(rig, 'PlayRate')
    rotation = _city_light_rotation(rig)
    lighting['final_minute'] = minute
    lighting['final_play_rate'] = rate
    lighting['final_rotation_deg'] = rotation.tolist()
    if (abs(minute - CITY_NOON_TIMELINE_MINUTE) > .01 or abs(rate) > 1e-6
            or np.max(np.abs(rotation - lighting['fixed_rotation_deg'])) > .05):
        raise RuntimeError('City day/night Timeline or rendered light drifted from 12:00')
