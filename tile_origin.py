"""Serve immutable map tile generations through a live HTTP origin."""
import argparse
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from threading import Lock
from types import MappingProxyType
from urllib.parse import parse_qs, urlsplit

NAME = re.compile(r'[a-zA-Z0-9_-]{1,48}')
KEY = re.compile(r'[0-9]{1,5}/[0-9]{1,5}')
MAX_TILE = 256 * 1024
MAX_TOTAL = 8 * 1024 * 1024


class PackageError(ValueError):
    pass


@dataclass(frozen=True)
class Pack:
    version: str
    tiles: MappingProxyType


def checked_name(name):
    if type(name) is not str or not NAME.fullmatch(name):
        raise PackageError('invalid version name')
    return name


def bounded_file(path, limit):
    if not path.is_file() or path.is_symlink():
        raise PackageError('package file missing or not regular')
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise PackageError('package exceeds byte limit')
    return data


def read_pack(root, version):
    folder = root / checked_name(version)
    if folder.is_symlink():
        raise PackageError('version must be a local directory')
    try:
        manifest = json.loads(bounded_file(folder / 'tiles.json', 128 * 1024))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise PackageError('invalid manifest') from exc
    if type(manifest) is not dict or not 1 <= len(manifest) <= 256:
        raise PackageError('invalid tile count')
    tiles = {}
    remaining = MAX_TOTAL
    for key, digest in manifest.items():
        if not KEY.fullmatch(key) or type(digest) is not str or not re.fullmatch('[a-f0-9]{64}', digest):
            raise PackageError('invalid tile key or digest')
        tile = bounded_file(folder / (key.replace('/', '_') + '.pgm'), min(MAX_TILE, remaining))
        if hashlib.sha256(tile).hexdigest() != digest:
            raise PackageError(f'checksum mismatch for tile {key}')
        tiles[key] = tile, digest
        remaining -= len(tile)
    return Pack(version, MappingProxyType(tiles))


class Origin:
    def __init__(self, root, version):
        self.root = root
        self.active = read_pack(root, version)
        self.lock = Lock()

    def activate(self, version, expected):
        with self.lock:
            if self.active.version != expected:
                return False
            proposed = read_pack(self.root, version)
            self.active = proposed
            return True


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def setup(self):
        self.request.settimeout(6)
        super().setup()

    def send(self, status, data, content_type, headers=None):
        self.send_response(status)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Content-Type', content_type)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def text(self, status, message):
        self.send(status, message.encode(), 'text/plain')

    def do_GET(self):
        pack = self.server.origin.active
        path = urlsplit(self.path).path
        if path == '/generation':
            self.text(200, pack.version)
            return
        key = path.removeprefix('/tile/')
        if not path.startswith('/tile/') or key not in pack.tiles:
            self.text(404, 'tile missing')
            return
        data, digest = pack.tiles[key]
        self.server.before_tile(pack.version, key)
        self.send(200, data, 'image/x-portable-graymap',
                  {'X-Tile-Generation': pack.version, 'ETag': f'"{digest}"'})

    def do_POST(self):
        endpoint = urlsplit(self.path)
        if endpoint.path != '/activate':
            self.text(404, 'unknown endpoint')
            return
        if self.headers.get('Content-Length', '0') != '0' or self.headers.get('Transfer-Encoding'):
            self.close_connection = True
            self.text(400, 'activation does not accept a body')
            return
        try:
            query = parse_qs(endpoint.query, max_num_fields=2, strict_parsing=True)
            if query.keys() != {'version', 'expected'} or any(len(value) != 1 for value in query.values()):
                raise PackageError('expected version and current generation')
            version, expected = checked_name(query['version'][0]), checked_name(query['expected'][0])
            activated = self.server.origin.activate(version, expected)
        except (OSError, ValueError) as exc:
            self.text(422, str(exc))
            return
        self.text(200, version) if activated else self.text(409, 'generation changed')

    def log_message(self, *args):
        pass


def server(root, version, port=0, before_tile=None):
    origin = Origin(root, version)
    http = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    http.origin = origin
    http.before_tile = before_tile or (lambda *_: None)
    return http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('version')
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    with server(args.root, args.version, args.port) as http:
        print(f'Listening at 127.0.0.1:{http.server_port}', flush=True)
        http.serve_forever()


if __name__ == '__main__':
    main()
