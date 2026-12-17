"""RGB capture shared by evaluation and reference recording; no camera motion."""
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import time
import tempfile

import numpy as np
from PIL import Image, UnidentifiedImageError

from rac_navbench.scripts.rgb_capture_profile import validate_rgb_frame

RELEASE_RGB_PROFILE = 'release_mvrc_rgb_v1'
RELEASE_HISTOGRAM_PROFILE = 'release_histogram_rgb_v1'
RELEASE_MAP_PROFILE = 'release_map_rgb_v1'
RELEASE_RGB_PROFILES = (RELEASE_RGB_PROFILE, RELEASE_HISTOGRAM_PROFILE)


def isolate_viewport_pawns(client, camera):
    """The MVRC viewport pawn follows the sensor; it must never be an obstacle."""
    def call(target, function, **kwargs):
        raw=client.request(f'vreflect {target} CALL_JSON {function} '+json.dumps(kwargs,separators=(',',':')))
        return json.loads(raw)
    owner=json.loads(client.request(f'vget /camera/{_camera_id(camera)}/id'))['actor_name']
    pawns=call('class:GameplayStatics','GetAllActorsOfClass',WorldContextObject=owner,
               ActorClass='/Script/Engine.Pawn')['OutActors']
    records=[]
    for pawn in pawns:
        if pawn['class']!='UnrealcvPawn': continue
        call(pawn['name'],'SetActorEnableCollision',bNewActorEnableCollision=False)
        if call(pawn['name'],'GetActorEnableCollision')['ReturnValue'] is not False:
            raise RuntimeError('MVRC viewport pawn still has collision enabled')
        records.append(dict(actor=pawn['name'],class_name=pawn['class'],collision_enabled=False))
    return records


def map_rgb_settings(map_id):
    """One fixed choice per map, shared by policies and reference recording."""
    profiles = json.loads(Path(__file__).with_name('map_rgb_profiles.json').read_text())
    settings = profiles['maps'].get(map_id)
    if settings is None:
        settings = development_rgb_maps().get(map_id)
    if settings is None:
        raise ValueError('1.0 RGB map has no reviewed configuration: '+str(map_id))
    return dict(map_id=map_id, rgb_map_version=profiles['version'], **settings)


def development_rgb_maps():
    return json.loads(Path(__file__).with_name('dev_city_rgb_profiles.json').read_text())


def evaluation_rgb_profile(source_root, map_id=None):
    """Select 1.0 rendering without altering the frozen package or v4 defaults."""
    manifest = json.loads((Path(source_root)/'manifest.json').read_text())
    version = str(manifest.get('benchmark_version', ''))
    if version != '1.0':
        return None
    if manifest.get('rgb_configuration'):
        root = Path(source_root).resolve()
        declared = root / manifest['rgb_configuration']
        if not declared.resolve().is_relative_to(root):
            raise ValueError('package RGB configuration must stay inside the package')
        expected = json.loads(Path(__file__).with_name('map_rgb_profiles.json').read_text())
        if manifest.get('evaluation_scope') == 'development':
            expected['development_maps'] = development_rgb_maps()
        if json.loads(declared.read_text()) != expected:
            raise ValueError('package RGB configuration differs from the installed runtime; use matching benchmark code')
    return map_rgb_settings(map_id)['rgb_capture_profile'] if map_id else RELEASE_MAP_PROFILE


def initialize_release_rgb(client, map_id, cameras, *, profile=RELEASE_RGB_PROFILE, rgb_profile=None):
    from rac_navbench.scripts.rgb_capture_profile import GLOBAL_RGB_COMMANDS, _apply_command
    if profile not in RELEASE_RGB_PROFILES or (profile == RELEASE_HISTOGRAM_PROFILE) != bool(rgb_profile):
        raise ValueError('1.0 RGB backend and camera settings disagree')
    record = dict(profile=profile, map_id=map_id, rgb_profile=rgb_profile, cameras={}, completed=False)
    if cameras:
        record['viewport_pawns'] = isolate_viewport_pawns(client,cameras[0])
    commands = GLOBAL_RGB_COMMANDS
    if map_id == 'StonePineForest':
        commands = (*commands[:4], 'vrun r.DynamicGlobalIlluminationMethod 0',
                    'vrun r.ReflectionMethod 0')
    defaults = {'r.TextureStreaming': 0, 'r.LensFlareQuality': 0, 'r.MotionBlurQuality': 0,
                'r.Fog': 1, 'r.Color.Grading': 1, 'r.BloomQuality': 5,
                'r.DepthOfFieldQuality': 2, 'r.SceneColorFringeQuality': 1}
    # Map loads do not reset console variables left by a preceding map.
    for command in (*commands, *(f'vrun {key} {value}' for key, value in defaults.items())):
        _apply_command(client, command, record)
    for variable, expected in defaults.items():
        actual = json.loads(client.request('vreflect class:KismetSystemLibrary CALL_JSON '
            'GetConsoleVariableIntValue '+json.dumps({'VariableName': variable},
                                                    separators=(',', ':'))))['ReturnValue']
        if type(actual) is not int or actual != expected:
            raise RuntimeError('1.0 RGB console setting did not apply: '+variable)
    # Exposure is a process-wide float. Reset it on the next map as well.
    offset = map_rgb_settings(map_id).get('exposure_offset_ev', 0)
    _apply_command(client, f'vrun r.ExposureOffset {offset:g}', record)
    actual = json.loads(client.request('vreflect class:KismetSystemLibrary CALL_JSON '
        'GetConsoleVariableFloatValue {"VariableName":"r.ExposureOffset"}'))['ReturnValue']
    if actual != offset:
        raise RuntimeError('1.0 RGB exposure offset did not apply')
    record['exposure_offset_ev'] = actual
    for camera in cameras:
        if profile == RELEASE_RGB_PROFILE:
            record['cameras'][str(camera)] = enable_mvrc(client, camera)
        else:
            from .camera_rgb import apply_profile
            actor = json.loads(client.request(f'vget /camera/{camera}/id'))['actor_name']
            record['cameras'][str(camera)] = apply_profile(client, camera, actor, rgb_profile)
    time.sleep(.75)
    record['completed'] = True
    return record


def transient_mvrc_rgb(client, camera, *, controlled_actor=None, size=(640, 360), timeout=45):
    """A unique server-visible file per request; do not accumulate policy PNGs."""
    with tempfile.TemporaryDirectory(prefix='rac_mvrc_') as directory:
        return capture_rgb(client, camera, 'mvrc', Path(directory)/'rgb.png',
                           controlled_actor=controlled_actor, size=size, timeout=timeout)


def transient_histogram_rgb(client, camera, *, controlled_actor=None, size=(640, 360), timeout=45):
    """Prime the frozen SceneCapture before reading RGB and original depth."""
    with _self_excluded(client, controlled_actor):
        first = client.request(f'vget /camera/{_camera_id(camera)}/lit png', timeout=timeout)
        if not isinstance(first, bytes):
            raise RuntimeError('SceneCapture prime did not return PNG bytes')
        time.sleep(.15)
        with tempfile.TemporaryDirectory(prefix='rac_histogram_') as directory:
            return capture_rgb(client, camera, 'scene', Path(directory)/'rgb.png', size=size, timeout=timeout)


def enable_mvrc(client, camera):
    """Verify the server implementation, not just the installed Python API."""
    camera = _camera_id(camera)
    commands = str(client.request('vget /unrealcv/commands', timeout=30))
    if not any(f'vget /camera/[{kind}]/mvrc/lit [str]' in commands
               for kind in ('uint', 'camera_id', 'str')):
        raise RuntimeError('server does not advertise MVRC RGB capture')
    responses = {}
    for command in (f'vset /camera/{camera}/mvrc/enabled true',
                    f'vget /camera/{camera}/mvrc/enabled',
                    f'vget /camera/{camera}/mvrc/initialized',
                    'vset /mvrc/use_sync_capture 1',
                    'vget /mvrc/use_sync_capture',
                    f'vget /camera/{camera}/mvrc/size',
                    f'vget /camera/{camera}/mvrc/exposure_locked',
                    f'vget /camera/{camera}/mvrc/frame_resolve_latency'):
        responses[command] = str(client.request(command, timeout=30)).strip()
    for field in ('enabled', 'initialized'):
        if responses[f'vget /camera/{camera}/mvrc/{field}'].lower() != 'true':
            raise RuntimeError('MVRC failed to initialize: '+json.dumps(responses))
    if responses['vget /mvrc/use_sync_capture'] != '1':
        raise RuntimeError('MVRC synchronous capture did not enable')
    return responses


def _camera_id(camera):
    if type(camera) is not int or camera < 0:
        raise ValueError('camera must be a non-negative integer')
    return camera


@contextmanager
def _self_excluded(client, actor):
    if actor is None:
        yield False
        return
    if not isinstance(actor, str) or not actor or any(c.isspace() for c in actor):
        raise ValueError('controlled actor must be a nonempty Unreal actor identifier')
    if str(client.request('vget /action/game/is_paused')).strip().lower() != 'true':
        raise RuntimeError('MVRC self-exclusion requires a paused world')

    def prop(target, field):
        return json.loads(client.request(f'vreflect {target} get {field}'))['value']

    # Reflection targets use short names; nested properties stay scoped to this actor.
    root = prop(actor, 'RootComponent')
    if not root['path'].rsplit('.', 1)[0].endswith('.'+actor):
        raise RuntimeError('controlled root resolved to another actor')
    hidden = prop(actor, 'bHidden')
    if type(hidden) is not bool:
        raise RuntimeError('controlled actor visibility is not readable')

    def visibility(flag):
        reply = json.loads(client.request(f'vreflect {actor} CALL_JSON SetActorHiddenInGame '
            + json.dumps(dict(bNewHidden=flag), separators=(',', ':'))))
        if reply.get('ReturnValue') is False or prop(actor, 'bHidden') is not flag:
            raise RuntimeError('controlled actor visibility readback differs')

    # MVRC does not inherit SceneCapture HiddenActors. Restore before other views.
    try:
        if not hidden:
            visibility(True)
        yield True
    finally:
        if not hidden:
            visibility(False)


def capture_rgb(client, camera, backend, output, *, size=(640, 360), controlled_actor=None, timeout=45):
    """Read SceneCapture bytes or MVRC's server-local PNG file without resizing.

    Run beside UE: MVRC currently exposes a server-file result, not TCP pixels.
    Its file write/read cost is included in the measured duration.
    For a controlled actor, MVRC hides all its visual components during capture
    and restores it after the asynchronous PNG completes; collision is untouched.
    For RGB-D, read depth after this RGB capture: following a pose change, an
    earlier depth-only request can still return the preceding rendered view.
    """
    camera = _camera_id(camera)
    if backend not in ('scene', 'mvrc'):
        raise ValueError('unknown RGB backend')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with _self_excluded(client, controlled_actor if backend == 'mvrc' else None) as excluded:
        if backend == 'scene':
            reply = client.request(f'vget /camera/{camera}/lit png', timeout=timeout)
            if not isinstance(reply, bytes):
                raise RuntimeError(f'SceneCapture did not return image bytes: {reply!r}')
            output.write_bytes(reply)
        else:
            reply = client.request(f'vget /camera/{camera}/mvrc/lit {output}', timeout=timeout)
            if not isinstance(reply, str) or reply.strip() != str(output):
                raise RuntimeError(f'MVRC did not produce the requested server file: {reply!r}')
        response_s = time.perf_counter()-started
        # MVRC acknowledges before its asynchronous ImageWriteQueue finishes.
        deadline = time.monotonic()+5
        while True:
            try:
                raw = output.read_bytes()
                with Image.open(BytesIO(raw)) as image:
                    if image.format != 'PNG' or image.mode not in ('RGB', 'RGBA') or image.size != size:
                        raise RuntimeError('RGB backend returned unexpected PNG dimensions or format')
                    rgb = np.asarray(image.convert('RGB')).copy()
                break
            except (OSError, UnidentifiedImageError) as error:
                if backend != 'mvrc' or time.monotonic() >= deadline:
                    raise RuntimeError('RGB image was not readable after capture') from error
                time.sleep(.01)
    return rgb, dict(backend=backend, output=output.name, response_s=response_s,
                    total_s=time.perf_counter()-started, bytes=len(raw),
                    statistics=validate_rgb_frame(rgb), self_exclusion=excluded,
                    transport='tcp_png' if backend == 'scene' else 'server_file_png')


def image_alignment(first, second):
    """Measure shared image geometry; this is not absolute RGB-D calibration."""
    import cv2
    sift = cv2.SIFT_create(nfeatures=1800, contrastThreshold=.015)
    a, da = sift.detectAndCompute(cv2.cvtColor(first, cv2.COLOR_RGB2GRAY), None)
    b, db = sift.detectAndCompute(cv2.cvtColor(second, cv2.COLOR_RGB2GRAY), None)
    if da is None or db is None or len(db) < 2:
        return dict(matches=0, inliers=0, affine=None)
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    matches = [m for m, n in pairs if m.distance < .7*n.distance]
    if len(matches) < 6:
        return dict(matches=len(matches), inliers=0, affine=None)
    x = np.float32([a[m.queryIdx].pt for m in matches])
    y = np.float32([b[m.trainIdx].pt for m in matches])
    affine, mask = cv2.estimateAffinePartial2D(x, y, method=cv2.RANSAC,
                                             ransacReprojThreshold=2.)
    if affine is None:
        return dict(matches=len(matches), inliers=0, affine=None)
    keep = mask.ravel().astype(bool)
    return dict(matches=len(matches), inliers=int(keep.sum()), affine=affine.tolist(),
                median_correspondence_distance_px=float(np.median(np.linalg.norm(x[keep]-y[keep], axis=1))))
