"""Serve immutable map tile generations through a live HTTP origin."""
import argparse
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import string
from threading import Lock, local
from types import MappingProxyType
from urllib.parse import parse_qs, urlsplit

NAME = re.compile(r'[a-zA-Z0-9_-]{1,48}')
KEY = re.compile(r'[0-9]{1,5}/[0-9]{1,5}')
VIEW = re.compile(r'[A-Za-z0-9_-]{1,64}')
MAX_TILE = 256 * 1024
MAX_TOTAL = 8 * 1024 * 1024
VIEW_ALPHABET = string.ascii_letters + string.digits + '-_'

# A candidate is read without holding the publication lock.  read_pack() still
# has its historical two-argument shape; the content store used to share tile
# bytes between live generations is supplied through this thread-local so the
# common digest of a small revision is read and allocated only once.
_read_context = local()


class PackageError(ValueError):
    pass


class Content:
    """Verified tile bytes shared by every generation that uses them."""

    def __init__(self):
        self.lock = Lock()
        self.data = {}

    def intern(self, digest, tile):
        with self.lock:
            existing = self.data.get(digest)
            if existing is None:
                self.data[digest] = tile
                return tile
            return existing

    def prune(self, digests):
        with self.lock:
            for digest in list(self.data):
                if digest not in digests:
                    del self.data[digest]


@dataclass(frozen=True)
class Pack:
    version: str
    tiles: MappingProxyType  # tile key -> (sha256 digest, verified bytes)


@dataclass(frozen=True)
class View:
    ident: str
    pack: Pack


@dataclass(frozen=True)
class Withdrawn:
    view: View
    bad_key: str


@dataclass(frozen=True)
class Outcome:
    status: int
    body: str
    view: str = None


def checked_name(name):
    if type(name) is not str or not NAME.fullmatch(name):
        raise PackageError('invalid version name')
    return name


def checked_view(value):
    if type(value) is not str or not VIEW.fullmatch(value):
        raise PackageError('invalid view identifier')
    return value


def new_view_id(used):
    while True:
        ident = ''.join(secrets.choice(VIEW_ALPHABET) for _ in range(22))
        if ident not in used:
            used.add(ident)
            return ident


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
    content = getattr(_read_context, 'content', None)
    tiles = {}
    remaining = MAX_TOTAL
    for key, digest in manifest.items():
        if not KEY.fullmatch(key) or type(digest) is not str or not re.fullmatch('[a-f0-9]{64}', digest):
            raise PackageError('invalid tile key or digest')
        tile = bounded_file(folder / (key.replace('/', '_') + '.pgm'), min(MAX_TILE, remaining))
        if hashlib.sha256(tile).hexdigest() != digest:
            raise PackageError(f'checksum mismatch for tile {key}')
        remaining -= len(tile)
        if content is not None:
            # Only verified bytes enter the shared store.  A byte-identical
            # revision keeps one copy instead of one copy per generation.
            tile = content.intern(digest, tile)
        tiles[key] = digest, tile
    return Pack(version, MappingProxyType(tiles))


class Origin:
    def __init__(self, root, version, before_read=None):
        self.root = root
        self.content = Content()
        self.before_read = before_read or (lambda *_: None)
        self.lock = Lock()
        self.used_views = set()
        self.active = View(new_view_id(self.used_views), self._load(version))
        self.previous = None
        self.withdrawn = None
        self.rollback_available = False
        self.epoch = 0

    def _load(self, version):
        self.before_read(version)
        saved = getattr(_read_context, 'content', None)
        _read_context.content = self.content
        try:
            return read_pack(self.root, version)
        finally:
            _read_context.content = saved

    def _prune(self):
        with self.lock:
            views = [self.active]
            if self.previous is not None:
                views.append(self.previous)
            if self.withdrawn is not None:
                views.append(self.withdrawn.view)
            digests = set()
            for view in views:
                digests.update(digest for digest, _ in view.pack.tiles.values())
        self.content.prune(digests)

    def activate(self, version, expected):
        with self.lock:
            if self.active.pack.version != expected:
                return Outcome(409, 'generation changed')
            epoch = self.epoch
        try:
            proposed = self._load(version)
        except (OSError, ValueError) as exc:
            with self.lock:
                changed = self.epoch != epoch
            self._prune()
            if changed:
                # A successful switch overtook this as-yet-uncommitted read.
                return Outcome(409, 'generation changed')
            return Outcome(422, str(exc))
        with self.lock:
            stale = self.epoch != epoch or self.active.pack.version != expected
            if not stale:
                previous = self.active
                view = View(new_view_id(self.used_views), proposed)
                self.previous = previous
                self.active = view
                self.withdrawn = None
                self.rollback_available = True
                self.epoch += 1
        self._prune()
        if stale:
            return Outcome(409, 'generation changed')
        return Outcome(200, proposed.version, view.ident)

    def rollback(self, expected, key):
        with self.lock:
            if self.active.ident != expected:
                return Outcome(409, 'generation changed')
            if not self.rollback_available or self.previous is None:
                return Outcome(409, 'no rollback available')
            if key not in self.active.pack.tiles:
                return Outcome(422, 'tile missing from current view')
            withdrawn = self.active
            restored = self.previous.pack
            view = View(new_view_id(self.used_views), restored)
            self.active = view
            self.withdrawn = Withdrawn(withdrawn, key)
            self.previous = None
            self.rollback_available = False
            self.epoch += 1
        self._prune()
        return Outcome(200, restored.version, view.ident)

    def resolve(self, key, requested):
        """Resolve a tile read against the current or just-withdrawn view.

        Returns (view, data, conflict) where conflict is None, 'missing' or a
        view identifier that the client should restart its mosaic with.
        """
        with self.lock:
            current = self.active
            withdrawn = self.withdrawn
            if requested is None or requested == current.ident:
                chosen = current
                bad_key = None
            elif withdrawn is not None and requested == withdrawn.view.ident:
                chosen = withdrawn.view
                bad_key = withdrawn.bad_key
            else:
                return None, None, current.ident
            entry = chosen.pack.tiles.get(key)
            if entry is None:
                return chosen, None, 'missing'
            if bad_key is not None and key == bad_key:
                return chosen, None, current.ident
            return chosen, entry, None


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

    def text(self, status, message, headers=None):
        self.send(status, message.encode(), 'text/plain', headers)

    def do_GET(self):
        endpoint = urlsplit(self.path)
        path = endpoint.path
        if path == '/generation':
            with self.server.origin.lock:
                view = self.server.origin.active
            self.text(200, view.pack.version, {'X-Tile-View': view.ident})
            return
        key = path.removeprefix('/tile/')
        if not path.startswith('/tile/'):
            self.text(404, 'tile missing')
            return
        try:
            query = parse_qs(endpoint.query, keep_blank_values=True)
        except ValueError as exc:
            self.text(422, str(exc))
            return
        if query.keys() - {'view'} or any(len(value) != 1 for value in query.values()):
            self.text(422, 'invalid view query')
            return
        requested = query.get('view', [None])[0]
        try:
            if requested is not None:
                checked_view(requested)
        except PackageError as exc:
            self.text(422, str(exc))
            return
        view, entry, conflict = self.server.origin.resolve(key, requested)
        if conflict == 'missing':
            self.text(404, 'tile missing')
            return
        if conflict is not None:
            self.text(409, 'view expired', {'X-Tile-View': conflict})
            return
        digest, data = entry
        self.server.before_tile(view.pack.version, key)
        self.send(200, data, 'image/x-portable-graymap',
                  {'X-Tile-Generation': view.pack.version, 'ETag': f'"{digest}"',
                   'X-Tile-View': view.ident})

    def do_POST(self):
        endpoint = urlsplit(self.path)
        if endpoint.path not in ('/activate', '/rollback'):
            self.text(404, 'unknown endpoint')
            return
        if self.headers.get('Content-Length', '0') != '0' or self.headers.get('Transfer-Encoding'):
            self.close_connection = True
            self.text(400, f'{endpoint.path[1:]} does not accept a body')
            return
        try:
            fields = ('version', 'expected') if endpoint.path == '/activate' else ('expected', 'tile')
            query = parse_qs(endpoint.query, max_num_fields=2, strict_parsing=True)
            if query.keys() != set(fields) or any(len(value) != 1 for value in query.values()):
                raise PackageError(f'expected {fields[0]} and {fields[1]}')
            if endpoint.path == '/activate':
                version, expected = checked_name(query['version'][0]), checked_name(query['expected'][0])
                outcome = self.server.origin.activate(version, expected)
            else:
                expected = checked_view(query['expected'][0])
                key = query['tile'][0]
                if not KEY.fullmatch(key):
                    raise PackageError('invalid tile coordinate')
                outcome = self.server.origin.rollback(expected, key)
        except (OSError, ValueError) as exc:
            self.text(422, str(exc))
            return
        headers = {'X-Tile-View': outcome.view} if outcome.status == 200 and outcome.view else None
        self.text(outcome.status, outcome.body, headers)

    def log_message(self, *args):
        pass


def server(root, version, port=0, before_tile=None, before_read=None):
    origin = Origin(root, version, before_read=before_read)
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
