"""Synthetic two-pixel tiles and an HTTP service fixture."""
from contextlib import contextmanager
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from tile_origin import server

OLD = b'P5\n2 1\n255\n\x12\x27'
NEW = b'P5\n2 1\n255\n\x12\x51'
SHARED = b'P5\n2 1\n255\n\x34\x78'


def pack(root, version, tile, *, damage=False):
    write_pack(root, version, {'3/5': tile, '4/5': SHARED}, damage=damage)


def write_pack(root, version, tiles, *, damage=False):
    path = root / version
    path.mkdir()
    manifest = {}
    for key, tile in tiles.items():
        digest = hashlib.sha256(tile).hexdigest()
        (path / (key.replace('/', '_') + '.pgm')).write_bytes(b'damaged' if damage else tile)
        manifest[key] = digest
    (path / 'tiles.json').write_text(json.dumps(manifest))


LATE = b'P5\n2 1\n255\n\x2A\x3C'


def build(root):
    pack(root, 'old', OLD)
    pack(root, 'new', NEW)
    pack(root, 'late', LATE)
    pack(root, 'broken', NEW, damage=True)


@contextmanager
def service(before_tile=None, before_read=None):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        build(root)
        with server(root, 'old', before_tile=before_tile, before_read=before_read) as http:
            thread = Thread(target=http.serve_forever, kwargs={'poll_interval': 0.02})
            thread.start()
            try:
                yield http.server_port
            finally:
                http.shutdown()
                thread.join(timeout=3)


@contextmanager
def served(before_tile=None, before_read=None):
    """Like service(), but exposes the pack root so a test can rewrite it."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        build(root)
        with server(root, 'old', before_tile=before_tile, before_read=before_read) as http:
            thread = Thread(target=http.serve_forever, kwargs={'poll_interval': 0.02})
            thread.start()
            try:
                yield root, http.server_port, http.origin
            finally:
                http.shutdown()
                thread.join(timeout=3)


@contextmanager
def client(port):
    conn = HTTPConnection('127.0.0.1', port, timeout=4)
    try:
        yield conn
    finally:
        conn.close()


def exchange(conn, path, method='GET'):
    conn.request(method, path)
    response = conn.getresponse()
    return response.status, response.getheader('X-Tile-Generation'), response.read()


def call(conn, path, method='GET'):
    """Return (status, generation, view, body) for one request."""
    conn.request(method, path)
    response = conn.getresponse()
    return (response.status, response.getheader('X-Tile-Generation'),
            response.getheader('X-Tile-View'), response.read())
