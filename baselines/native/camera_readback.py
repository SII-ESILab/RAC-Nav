"""Use UE's synchronous readback for SceneCapture, without changing its renderer."""


def synchronous_readback(client, cameras):
    if str(client.request('vget /action/game/is_paused')).strip().lower() != 'true':
        raise RuntimeError('Synchronous camera readback setup requires a paused world; pause before RGB initialization')
    verified = []
    for camera in cameras:
        client.request(f'vset /camera/{camera}/use_fast_capture 0')
        actual = str(client.request(f'vget /camera/{camera}/use_fast_capture')).strip().lower()
        if actual not in ('0', 'false'):
            raise RuntimeError(f'Camera {camera} did not enable synchronous readback ({actual!r}); '
                               'use a UE build advertising use_fast_capture and verify its readback')
        verified.append(camera)
    return verified


def install(runner):
    from rac_navbench.vln import rgb_backends
    original = rgb_backends.initialize_release_rgb

    def initialize(client, map_id, cameras, **settings):
        result = original(client, map_id, cameras, **settings)
        if settings.get('profile', rgb_backends.RELEASE_RGB_PROFILE) != rgb_backends.RELEASE_HISTOGRAM_PROFILE:
            return result
        verified = synchronous_readback(client, cameras)
        result['camera_readback'] = dict(mode='synchronous', verified_camera_ids=verified,
                                        rgb_profile='unchanged', capture_schedule='unchanged')
        return result

    # The runner holds an imported alias; private method cameras import the module.
    runner.initialize_release_rgb = initialize
    rgb_backends.initialize_release_rgb = initialize


def histogram_without_wait(verified_cameras):
    """Keep both published PNG reads/validation, only omit the 150 ms sleep."""
    from pathlib import Path
    import tempfile
    from rac_navbench.vln.rgb_backends import capture_rgb, _camera_id, _self_excluded
    owned = {str(camera) for camera in verified_cameras}

    def capture(client, camera, *, controlled_actor=None, size=(640, 360)):
        if str(camera) not in owned:
            raise RuntimeError('No-wait RGB requested an unconfigured camera; verify owned synchronous cameras first')
        with _self_excluded(client, controlled_actor):
            first = client.request(f'vget /camera/{_camera_id(camera)}/lit png', timeout=45)
            if not isinstance(first, bytes):
                raise RuntimeError('SceneCapture prime did not return PNG bytes')
            with tempfile.TemporaryDirectory(prefix='sbx_histogram_') as directory:
                rgb, record = capture_rgb(client, camera, 'scene', Path(directory)/'rgb.png', size=size)
        record.update(settle_wait_s=0., readback='synchronous', prime_read_retained=True)
        return rgb, record
    return capture


def configure_histogram_no_wait(rig):
    """Enable the accepted capture protocol without image probes or extra waits."""
    if rig.mvrc:
        return dict(status='not_applicable', reason='MVRC capture retains its native path', selected_wait_s=None)
    cameras = sorted(set(rig.pool.values()))
    if not cameras or rig.base_camera in cameras:
        raise RuntimeError('Histogram no-wait requires private camera IDs excluding the benchmark camera; fix the camera pool')
    verified = synchronous_readback(rig.client, cameras)
    rig.capture_rgb = histogram_without_wait(verified)
    return dict(status='enabled', selected_wait_s=0., verified_camera_ids=verified,
                image_noise_gate=False, startup_image_probes=0, prime_read_retained=True,
                public_camera='unchanged', observation_clock='unchanged')


configure_flowpilot_no_wait = configure_histogram_no_wait
