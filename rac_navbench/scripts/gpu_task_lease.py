"""Transfer one task-owned exclusive GPU flock to additional private workers."""
import array
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import socket
import threading


def receive_lease(path, token):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(3.)
        client.connect(str(path))
        client.sendall(json.dumps({'token': token}).encode())
        data, ancillary, _, _ = client.recvmsg(128, socket.CMSG_SPACE(array.array('i').itemsize))
        if data != b'lease':
            raise RuntimeError('GPU task lease authentication failed')
        descriptors = array.array('i')
        for level, kind, payload in ancillary:
            if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                descriptors.frombytes(payload[:len(payload) - len(payload) % descriptors.itemsize])
        if len(descriptors) != 1:
            for fd in descriptors:
                os.close(fd)
            raise RuntimeError('GPU task lease did not return one descriptor')
        return descriptors[0]


def validate_lease(fd, lock_path):
    held, expected = os.fstat(fd), Path(lock_path).stat()
    if (held.st_dev, held.st_ino) != (expected.st_dev, expected.st_ino):
        raise RuntimeError('GPU lease descriptor points to a different resource')
    # A separate open description must be excluded by the inherited lease.
    with Path(lock_path).open('a') as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        fcntl.flock(probe, fcntl.LOCK_UN)
    raise RuntimeError('GPU task lease is not exclusively locked')


@contextmanager
def export_lease(fd, path, token):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    path.chmod(0o600)
    server.listen(8)
    server.settimeout(.2)
    stop = threading.Event()
    def serve():
        while not stop.is_set():
            try:
                connection, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with connection:
                connection.settimeout(2.)
                try:
                    if json.loads(connection.recv(4096)).get('token') == token:
                        connection.sendmsg([b'lease'], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array('i', [fd]))])
                    else:
                        connection.sendall(b'denied')
                except (ValueError, OSError):
                    continue
    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        server.close()
        thread.join(timeout=3.)
        path.unlink(missing_ok=True)
