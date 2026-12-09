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


def pack(root, version, tile, *, damage=False):
    path = root / version
    path.mkdir()
    (path / '3_5.pgm').write_bytes(b'damaged' if damage else tile)
    (path / 'tiles.json').write_text(json.dumps({'3/5': hashlib.sha256(tile).hexdigest()}))


@contextmanager
def service(before_tile=None):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        pack(root, 'old', OLD)
        pack(root, 'new', NEW)
        pack(root, 'broken', NEW, damage=True)
        with server(root, 'old', before_tile=before_tile) as http:
            thread = Thread(target=http.serve_forever, kwargs={'poll_interval': 0.02})
            thread.start()
            try:
                yield http.server_port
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
