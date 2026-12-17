"""Explicit RGB-only settings for existing UnrealCV cameras.

Call before task timing and before the first lit capture, after creating every
camera. Initialize the caller in RGB quality rather than capturing a geometry
baseline first. This module never moves a
camera, changes the simulation clock, or configures depth/collision/navigation.
Acknowledged settings and image statistics are recorded, not claimed as visual
acceptance. Callers retain the record and perform real UE visual verification.
"""
from io import BytesIO
import hashlib
import json
import math
from numbers import Integral
import time

import numpy as np
from PIL import Image

PROFILE = 'q3_lumen_ldr_histogram_auto_exposure_v1'
FOREST_PROFILE = 'q3_collection_native_forest_v1'
DEFAULT_RGB_EXPOSURE_BIAS = 0.0
MAP_RGB_EXPOSURE_BIAS = {'EnglishCollege': -1.0}
MAX_WHITE_PIXEL_FRACTION = 0.9
HANGAR_SENSOR_SETTINGS = {'r.AntiAliasingMethod':1, 'r.MotionBlurQuality':0,
    'r.DepthOfFieldQuality':0, 'r.BloomQuality':0, 'r.LensFlareQuality':0,
    'r.SceneColorFringeQuality':0}
GLOBAL_RGB_COMMANDS = (
    'vrun sg.ShadowQuality 3',
    'vrun sg.TextureQuality 3',
    'vrun sg.EffectsQuality 3',
    'vrun sg.PostProcessQuality 3',
    'vrun r.DynamicGlobalIlluminationMethod 1',
    'vrun r.ReflectionMethod 1',
)


class RGBCaptureError(RuntimeError):
    """Failure with the partial command/frame record attached."""

    def __init__(self, message, record):
        super().__init__(message)
        self.record = record


def rgb_exposure_bias(map_id):
    return MAP_RGB_EXPOSURE_BIAS.get(map_id, DEFAULT_RGB_EXPOSURE_BIAS)


def _camera_id(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError('camera ID must be an actual non-negative integer')
    return int(value)


def camera_rgb_commands(camera_id, map_id):
    camera_id = _camera_id(camera_id)
    # Collection deliberately excludes Forest from its eight-map LDR/exposure
    # correction. Its fresh sensor retains native scene color and map exposure.
    if map_id == 'StonePineForest':
        return []
    prefix = f'vset /camera/{camera_id}/'
    return [prefix + setting for setting in (
        'illumination Lumen', 'reflection Lumen', 'lit_source ldr',
        'exposure_method histogram', 'physical_exposure 0',
        f'exposure_bias {rgb_exposure_bias(map_id):g}',
    )]


def _verify_native_forest_camera(client, camera_id, record):
    """Reject a previously overridden sensor instead of calling it native."""
    try:
        raw, _ = _request(client, 'vget /cameras/ids', record)
        matches = [row for row in json.loads(raw) if row.get('index') == camera_id]
        if len(matches) != 1 or not matches[0].get('actor_name'):
            raise ValueError('numeric camera index is ambiguous')
        actor = matches[0]['actor_name']
        prefix = f'vreflect {actor} get FusionCamSensor.LitCamSensor.'
        raw, _ = _request(client, prefix + 'PostProcessSettings', record)
        settings = json.loads(raw)['value']
        fields = (
            'AutoExposureMethod', 'AutoExposureMinBrightness', 'AutoExposureMaxBrightness',
            'AutoExposureBias', 'AutoExposureSpeedUp', 'AutoExposureSpeedDown',
            'AutoExposureApplyPhysicalCameraExposure', 'DynamicGlobalIlluminationMethod',
            'ReflectionMethod',
        )
        if any(settings.get('bOverride_' + key) is not False for key in fields):
            raise ValueError('Forest sensor contains overrides absent from collection')
        raw, _ = _request(client, prefix + 'CaptureSource', record)
        if json.loads(raw)['value'] != 'SCS_SceneColorHDR':
            raise ValueError('Forest sensor differs from collection scene-color capture')
        record.setdefault('forest_native_camera_readback', []).append(dict(
            camera_id=camera_id, camera_actor=actor, capture_source='SCS_SceneColorHDR',
            postprocess_overrides={key: False for key in fields}, verified=True))
    except RGBCaptureError:
        raise
    except (ValueError, KeyError, TypeError) as error:
        raise RGBCaptureError(f'Forest native RGB readback failed: {error}', record) from error


def rgb_statistics(rgb):
    """Measure unmodified uint8 RGB; 90% near-white is a catastrophe check."""
    array = np.asarray(rgb)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3 or not array.size:
        raise ValueError('expected non-empty HxWx3 uint8 raw RGB')
    luminance = array.astype(np.float64) @ np.array([.2126, .7152, .0722])
    return {
        'shape': list(array.shape),
        'near_white_channel_threshold': 247,
        'near_white_fraction': float(np.mean(np.all(array >= 247, axis=-1))),
        'channel_mean': array.mean(axis=(0, 1)).tolist(),
        'luminance_quantiles_0_255': np.percentile(luminance, [5, 50, 95]).tolist(),
        'minimum_channel_value': int(array.min()),
        'maximum_channel_value': int(array.max()),
    }


def validate_rgb_frame(rgb):
    statistics = rgb_statistics(rgb)
    if statistics['near_white_fraction'] >= MAX_WHITE_PIXEL_FRACTION:
        raise RGBCaptureError('RGB frame is catastrophically near-white', statistics)
    return statistics


def _clock_value(clock_now):
    if clock_now is None:
        return None
    value = float(clock_now())
    if not math.isfinite(value):
        raise ValueError('simulation clock must be finite')
    return value


def _check_clock(clock_now, before, record):
    after = _clock_value(clock_now)
    record.update(clock_before_s=before, clock_after_s=after,
                  clock_verified=clock_now is not None)
    if before is not None and abs(after - before) > 1e-5:
        raise RGBCaptureError('simulation clock advanced during RGB initialization/capture', record)


def _request(client, command, record):
    entry = {'command': command}
    record.setdefault('queries', []).append(entry)
    try:
        response = client.request(command, timeout=20)
    except Exception as error:
        entry['error'] = f'{type(error).__name__}: {error}'
        raise RGBCaptureError(f'RGB request failed: {command}', record) from error
    return response, entry


def _apply_command(client, command, record):
    response, entry = _request(client, command, record)
    if isinstance(response, bytes):
        try:
            response = response.decode('utf-8')
        except UnicodeDecodeError as error:
            entry['response_type'] = 'undecodable bytes'
            raise RGBCaptureError(f'invalid RGB setting acknowledgement: {command}', record) from error
    entry['response'] = response if isinstance(response, (str, int, float, bool, list, dict, type(None))) else repr(response)
    entry['acknowledged'] = isinstance(response, str) and response.strip().lower() == 'ok'
    if not entry['acknowledged']:
        raise RGBCaptureError(f'invalid RGB setting acknowledgement: {command}', record)


def capture_rgb_frame(client, camera_id, *, record=None, clock_now=None, reject_white=True):
    """Return decoded raw RGB, recording response metadata without image payloads."""
    camera_id = _camera_id(camera_id)
    record = {} if record is None else record
    before = _clock_value(clock_now)
    encoded, entry = _request(client, f'vget /camera/{camera_id}/lit png', record)
    if not isinstance(encoded, (bytes, bytearray)):
        entry['response'] = str(encoded)
        raise RGBCaptureError('RGB capture did not return encoded image bytes', record)
    entry.update(byte_count=len(encoded), encoded_sha256=hashlib.sha256(encoded).hexdigest())
    try:
        with Image.open(BytesIO(encoded)) as image:
            if image.format not in ('PNG', 'BMP') or image.mode not in ('RGB', 'RGBA'):
                raise ValueError('expected PNG/BMP RGB or RGBA capture')
            rgb = np.asarray(image.convert('RGB'), dtype=np.uint8).copy()
        entry['statistics'] = rgb_statistics(rgb)
    except Exception as error:
        entry['error'] = f'{type(error).__name__}: {error}'
        raise RGBCaptureError('malformed RGB image response', record) from error
    _check_clock(clock_now, before, entry)
    if reject_white and entry['statistics']['near_white_fraction'] >= MAX_WHITE_PIXEL_FRACTION:
        raise RGBCaptureError('RGB frame is catastrophically near-white', record)
    return rgb


def apply_rgb_profile(client, map_id, camera_ids, *, record=None, clock_now=None,
                      settle_seconds=.75, warmup_frames=2):
    """Configure q3 globally and each actual camera, then discard warmup RGB.

    Provide clock_now only while native simulation is paused. The helper never
    pauses/advances the world. During warmup earlier white frames are logged;
    the last frame of every camera must pass the catastrophic-white check.
    """
    ids = [_camera_id(value) for value in camera_ids]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('provide unique actual camera IDs')
    if not isinstance(map_id, str) or not map_id:
        raise ValueError('map_id must be the exact non-empty map ID')
    if isinstance(warmup_frames, bool) or not isinstance(warmup_frames, Integral) or warmup_frames < 2:
        raise ValueError('at least two RGB warmup frames are required per camera')
    if not math.isfinite(settle_seconds) or settle_seconds < .75:
        raise ValueError('RGB initialization requires at least 0.75 seconds settling')
    record = {} if record is None else record
    before = _clock_value(clock_now)
    forest = map_id == 'StonePineForest'
    record.update(profile=FOREST_PROFILE if forest else PROFILE, map_id=map_id,
                  exposure_bias=None if forest else rgb_exposure_bias(map_id),
                  camera_ids=ids, settle_seconds=settle_seconds, cameras=[],
                  maximum_white_pixel_fraction=MAX_WHITE_PIXEL_FRACTION,
                  visual_acceptance=False, completed=False)
    commands = GLOBAL_RGB_COMMANDS
    if forest:
        # Match the collection runtime; do not enable Lumen for this map.
        commands = (*GLOBAL_RGB_COMMANDS[:4],
                    'vrun r.DynamicGlobalIlluminationMethod 0', 'vrun r.ReflectionMethod 0')
    for command in commands:
        _apply_command(client, command, record)
    if map_id == 'Hangar':
        # Same-clock native captures isolate TSR trails on the teleported
        # crowd. Use one common sensor profile for validation and test.
        record['profile']='q3_lumen_ldr_histogram_hangar_fxaa_v2'
        record['map_render_settings']={}
        for variable,value in HANGAR_SENSOR_SETTINGS.items():
            _apply_command(client,f'vrun {variable} {value}',record)
            command=('vreflect class:KismetSystemLibrary CALL_JSON GetConsoleVariableIntValue '+
                     json.dumps({'VariableName':variable},separators=(',',':')))
            raw,_=_request(client,command,record)
            actual=json.loads(raw)['ReturnValue']
            if type(actual) is not int or actual != value:
                raise RGBCaptureError('Hangar sensor render setting readback differs: '+variable,record)
            record['map_render_settings'][variable]=actual
        record['map_render_readback_verified']=True
    for camera_id in ids:
        for command in camera_rgb_commands(camera_id, map_id):
            _apply_command(client, command, record)
        if map_id == 'StonePineForest':
            _verify_native_forest_camera(client, camera_id, record)
    time.sleep(settle_seconds)
    for camera_id in ids:
        camera = {'camera_id': camera_id, 'discarded_frames': int(warmup_frames), 'warmup_statistics': []}
        record['cameras'].append(camera)
        for _ in range(warmup_frames):
            rgb = capture_rgb_frame(client, camera_id, record=record, clock_now=clock_now, reject_white=False)
            camera['warmup_statistics'].append(rgb_statistics(rgb))
        if camera['warmup_statistics'][-1]['near_white_fraction'] >= MAX_WHITE_PIXEL_FRACTION:
            raise RGBCaptureError(f'camera {camera_id} remains catastrophically near-white after warmup', record)
    _check_clock(clock_now, before, record)
    record['completed'] = True
    return record
