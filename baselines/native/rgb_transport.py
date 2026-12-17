"""Lossless private-camera transport; keep rendering and RGB validation unchanged."""
from io import BytesIO
import time

import numpy as np
from PIL import Image, UnidentifiedImageError


def bmp_capture(cameras, *, mvrc):
    """Retain Histogram's two synchronous reads without PNG compression.

    Only qualified FlowPilot private cameras use this factory. PNG remains the
    default; there is no renderer substitution or fallback after a bad capture.
    """
    from rac_navbench.vln.rgb_backends import _camera_id, _self_excluded
    from rac_navbench.scripts.rgb_capture_profile import validate_rgb_frame
    if mvrc:
        raise ValueError('Packaged MVRC always writes PNG; retain its published PNG transport')
    owned = set(cameras)
    if not owned or any(type(camera) is not int or camera<0 for camera in owned):
        raise ValueError('BMP capture requires configured private camera IDs')

    def capture(client, camera, *, controlled_actor=None, size=(640, 360)):
        if type(camera) is not int or camera not in owned:
            raise RuntimeError('BMP requested an unconfigured camera; configure the owned synchronous camera pool first')
        started = time.perf_counter()
        with _self_excluded(client, controlled_actor) as excluded:
            prime = client.request(f'vget /camera/{_camera_id(camera)}/lit bmp', timeout=45)
            if not isinstance(prime, bytes):
                raise RuntimeError('SceneCapture prime did not return BMP bytes; verify this UE build supports lit bmp')
            raw = client.request(f'vget /camera/{_camera_id(camera)}/lit bmp', timeout=45)
            if not isinstance(raw, bytes):
                raise RuntimeError('SceneCapture did not return BMP bytes; verify this UE build supports lit bmp')
            response_s = time.perf_counter()-started
            try:
                with Image.open(BytesIO(raw)) as image:
                    if image.format!='BMP' or image.mode not in ('RGB', 'RGBA') or image.size!=size:
                        raise RuntimeError('RGB backend returned unexpected BMP dimensions or format; keep PNG until this UE build is qualified')
                    rgb = np.asarray(image.convert('RGB')).copy()
            except (OSError, UnidentifiedImageError) as error:
                raise RuntimeError('BMP image was not readable after capture; inspect the private camera transport') from error
        record = dict(backend='scene', output='rgb.bmp',
            response_s=response_s, total_s=time.perf_counter()-started, bytes=len(raw),
            statistics=validate_rgb_frame(rgb), self_exclusion=excluded,
            transport='tcp_bmp', codec='bmp', settle_wait_s=0., readback='synchronous', prime_read_retained=True)
        return rgb, record
    return capture


def configure_flowpilot_bmp(rig):
    cameras = sorted(set(rig.pool.values()))
    if (rig.profile['method_key']!='flowpilot-dst' or not cameras
            or rig.base_camera in cameras):
        raise RuntimeError('BMP transport requires FlowPilot private cameras excluding the benchmark camera')
    if rig.mvrc:
        return dict(status='not_applicable', codec='png', requested_codec='bmp',
                    reason='Packaged MVRC always writes PNG, independently of file extension',
                    renderer='unchanged', public_camera='unchanged')
    from .camera_readback import synchronous_readback
    synchronous_readback(rig.client, cameras)
    rig.capture_rgb = bmp_capture(cameras, mvrc=False)
    return dict(status='enabled',codec='bmp', private_camera_ids=cameras, renderer='unchanged',
                prime_read_retained=True, public_camera='unchanged')
