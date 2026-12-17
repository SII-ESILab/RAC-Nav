"""Explicit map RGB corrections; world lights and metric sensors stay intact."""
import json
import math


def apply_profile(client, camera, actor, profile):
    """Reuse collection exposure/fog recipes on explicitly selected maps."""
    if profile is None:
        return None
    old = (set(profile) == {'version', 'exposure_bias'} and
           profile['version'] == 'complete_histogram_sensor_v1')
    flags = ('disable_fog', 'disable_color_grading')
    new = (profile.get('version') == 'map_rgb_sensor_v2' and
           set(profile) <= {'version', 'exposure_bias', *flags} and
           ('exposure_bias' in profile or any(profile.get(k) is True for k in flags)) and
           all(k not in profile or profile[k] is True for k in flags))
    if not (old or new):
        raise ValueError('unknown camera RGB profile')
    bias = float(profile['exposure_bias']) if 'exposure_bias' in profile else None
    if bias is not None and (not math.isfinite(bias) or not -4 <= bias <= 4):
        raise ValueError('invalid exposure compensation')
    commands = [] if bias is None else [f'vset /camera/{camera}/lit_source ldr',
        f'vset /camera/{camera}/exposure_method histogram',
        f'vset /camera/{camera}/auto_brightness -10 20',
        f'vset /camera/{camera}/auto_speed 100 100',
        f'vset /camera/{camera}/physical_exposure 0',
        f'vset /camera/{camera}/exposure_bias {bias:g}']
    variables = [] if bias is None else ['r.MotionBlurQuality', 'r.DepthOfFieldQuality', 'r.BloomQuality',
                 'r.LensFlareQuality', 'r.SceneColorFringeQuality']
    if profile.get('disable_fog'):
        variables.append('r.Fog')
    if profile.get('disable_color_grading'):
        variables.append('r.Color.Grading')
    for command in commands+['vrun '+v+' 0' for v in variables]:
        if str(client.request(command, timeout=30)).strip().lower() != 'ok':
            raise RuntimeError('RGB profile command rejected: '+command)
    actual = {}
    for variable in variables:
        raw = client.request('vreflect class:KismetSystemLibrary CALL_JSON GetConsoleVariableIntValue '+
            json.dumps(dict(VariableName=variable),separators=(',',':')), timeout=30)
        try:
            value = json.loads(raw)['ReturnValue']
        except (ValueError,TypeError,KeyError) as error:
            raise RuntimeError(f'cannot read RGB render setting {variable}: {raw!r}') from error
        if type(value) is not int or value != 0:
            raise RuntimeError('RGB render setting readback differs: '+variable)
        actual[variable] = value
    if bias is None:
        return dict(requested=profile, commands=commands, render_readback=actual, verified=True,
                    scope='explicit instance rendering only; no exposure, world-light, geometry, depth or scene-time changes')
    prefix = f'vreflect {actor} get FusionCamSensor.LitCamSensor.'
    source = json.loads(client.request(prefix+'CaptureSource', timeout=30))['value']
    settings = json.loads(client.request(prefix+'PostProcessSettings', timeout=30))['value']
    expected = dict(AutoExposureMinBrightness=-10,AutoExposureMaxBrightness=20,
                    AutoExposureSpeedUp=100,AutoExposureSpeedDown=100,AutoExposureBias=bias)
    if source != 'SCS_FinalColorLDR' or settings.get('AutoExposureMethod') != 'AEM_Histogram':
        raise RuntimeError('RGB source or exposure method readback differs')
    for key, value in expected.items():
        measured = float(settings.get(key, float('inf')))
        if settings.get('bOverride_'+key) is not True or not math.isfinite(measured) or abs(measured-value) > 1e-4:
            raise RuntimeError('RGB exposure readback differs: '+key)
    if (settings.get('bOverride_AutoExposureMethod') is not True or
            settings.get('bOverride_AutoExposureApplyPhysicalCameraExposure') is not True or
            settings.get('AutoExposureApplyPhysicalCameraExposure') is not False):
        raise RuntimeError('RGB physical exposure readback differs')
    return dict(requested=profile, commands=commands, capture_source=source,
                exposure_readback={k:settings[k] for k in expected},
                render_readback=actual, verified=True,
                scope='RGB exposure and explicit instance rendering; no world-light, geometry, depth or scene-time changes')
