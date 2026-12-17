"""Bind an owned renderer to its NVML PID by serialized graphics-context birth.

Opt-in for containers where NVML exposes host PIDs. Existing contexts are never
adopted. Ambiguous or absent new contexts fail; physical UUID validation remains
with the caller's original renderer check.
"""
import fcntl
import json
import os
from pathlib import Path
import stat
import tempfile
import time
import xml.etree.ElementTree as ET

import psutil


def enabled():
    return os.environ.get('SOCIALNAV_NVML_PID_NAMESPACE_BINDING') == '1'


def graphics_pids(xml):
    return {int(p.findtext('pid')) for g in ET.fromstring(xml).findall('gpu')
            for p in g.findall('processes/process_info') if 'G' in p.findtext('type', '')}


def born_renderer_pid(before, after):
    candidates = graphics_pids(after) - set(before)
    if len(candidates) != 1:
        raise RuntimeError(f'Expected exactly one newly created NVML renderer, observed {sorted(candidates)}')
    return candidates.pop()


def registry():
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    root = Path('/tmp')/f'socialnav-renderer-pids-{os.getuid()}-{boot}'
    root.mkdir(mode=0o700, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError('Renderer PID directory is not private')
    return root


def save(path, row):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        json.dump(row, f); temporary = f.name
    os.replace(temporary, path)


def owned_identity(pid):
    process = psutil.Process(pid)
    if process.uids().real != os.getuid() or process.status() == psutil.STATUS_ZOMBIE:
        raise RuntimeError('Renderer process is not owned and alive')
    return dict(pid=pid, created_at=process.create_time(), command=process.cmdline())


class RendererBirth:
    def __init__(self, xml_reader, output):
        self.root = registry()
        self.output = Path(output)
        self.lock = (self.root/'birth.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX)
            self.before = sorted(graphics_pids(xml_reader()))
        except BaseException:
            self.close()
            raise
        self.path = None

    def attach(self, pid, expected_uuid, expected_binary=None):
        deadline = time.monotonic()+5.
        while True:
            identity = owned_identity(pid)
            if identity['command']:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError('Renderer command line did not become readable')
            time.sleep(.01)
        if expected_binary is not None and identity['command'][0] != str(expected_binary):
            raise RuntimeError('Renderer executable differs from its launched binary')
        self.path = self.root/(str(pid)+'.json')
        save(self.path, dict(**identity, expected_uuid=expected_uuid,
             before_graphics_pids=self.before, binding_method='serialized_graphics_context_birth_v1'))

    def bind_when_visible(self, xml_reader, pid, expected_uuid, *, deadline):
        """Finish PID attribution before map loading, while holding birth.lock.

        Only context creation needs serialization. The caller must still check
        the actual primary rendering GPU once the loaded map becomes ready.
        Use its existing startup deadline rather than extending that budget.
        """
        while time.monotonic() < deadline:
            after = xml_reader()
            candidates = graphics_pids(after)-set(self.before)
            if candidates:
                # More than one birth is ambiguous and fails immediately.
                candidate = born_renderer_pid(self.before, after)
                expected = owned_identity(pid)['command'][0]
                names = {p.findtext('process_name')
                    for g in ET.fromstring(after).findall('gpu')
                    for p in g.findall('processes/process_info')
                    if p.findtext('pid') == str(candidate) and 'G' in p.findtext('type', '')}
                # An unrelated process outside this launch protocol could start
                # before our renderer. Never attribute its first context to us.
                # If NVML cannot name the executable, retain the original lock
                # until map readiness and use the original late attribution.
                if any(not name or not name.startswith('/') for name in names):
                    return None
                if names != {expected}:
                    raise RuntimeError('New NVML renderer executable differs from the owned launch')
                return resolve_renderer_pid(after, pid, expected_uuid)
            owned_identity(pid)
            time.sleep(.1)
        raise TimeoutError('Renderer graphics context did not appear before startup deadline')

    def close(self):
        if getattr(self, 'path', None) is not None and self.path.exists():
            save(self.output/'renderer_process_namespace.json', json.loads(self.path.read_text()))
        if getattr(self, 'lock', None) is not None:
            self.lock.close()
            self.lock = None


def resolve_renderer_pid(xml, pid, expected_uuid):
    if not enabled():
        return pid
    path = registry()/(str(pid)+'.json')
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError('Renderer PID binding is not a private owned file')
    row = json.loads(path.read_text())
    if row['expected_uuid'] != expected_uuid or owned_identity(pid) != {
            k: row[k] for k in ('pid', 'created_at', 'command')}:
        raise RuntimeError('Renderer PID binding process or GPU identity changed')
    if 'nvml_pid' not in row:
        row['nvml_pid'] = born_renderer_pid(row['before_graphics_pids'], xml)
        save(path, row)
    if row['nvml_pid'] not in graphics_pids(xml):
        raise RuntimeError('Bound NVML renderer disappeared')
    return row['nvml_pid']
