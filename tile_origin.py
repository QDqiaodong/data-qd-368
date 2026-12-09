"""Serve immutable map tile generations through a live HTTP origin."""
import argparse
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import string
from threading import Lock, local
from types import MappingProxyType
from urllib.parse import parse_qs, unquote, urlsplit

NAME = re.compile(r'[a-zA-Z0-9_-]{1,48}')
KEY = re.compile(r'[0-9]{1,5}/[0-9]{1,5}')
VIEW = re.compile(r'[A-Za-z0-9_-]{1,64}')
MAX_TILE = 256 * 1024
MAX_TOTAL = 8 * 1024 * 1024
VIEW_ALPHABET = string.ascii_letters + string.digits + '-_'

# Revision (patch) limits from the operator protocol.
PATCH_MAX_ITEMS = 16
PATCH_MAX_TOTAL = 4 * 1024 * 1024
PATCH_MAX_ADDS = 64
PATCH_STATE_FILE = 'patch.json'
PATCH_TMP_FILE = '.patch.json.tmp'
PATCH_FORMAT = 1
PATCH_MANIFEST_LIMIT = 256 * 1024

# Rectangular cutout (POST /cutout) protocol limits.
CUTOUT_MAX_BODY = 32 * 1024
CUTOUT_MAX_CELLS = 256
CUTOUT_MAX_SIDE = 256
CUTOUT_MAX_PIXELS = 8 * 1024 * 1024
CUTOUT_CHUNK = 64 * 1024
_PGM_SPACE = frozenset((9, 10, 11, 12, 13, 32))

# Archive sealing / disaster-recovery protocol.
ARCHIVE_STATE_FILE = 'archive-state.json'
ARCHIVE_BLOB_DIR = 'blobs'
ARCHIVE_TMP_DIR = 'tmp'
ARCHIVE_FORMAT = 1
ARCHIVE_MAX_RETAINED = 2
REQUIRED_MIN_TILES = 1
REQUIRED_MAX_TILES = 256


class CutoutError(Exception):
    """A malformed cutout request; every rejection answers HTTP 422."""

    def __init__(self, message, close=False):
        super().__init__(message)
        self.status = 422
        self.message = message
        # The request body could not be consumed, so the connection must close.
        self.close = close


def parse_pgm_pixels(data, side):
    """Return a zero-copy memoryview of a valid P5/255 ``side`` square tile.

    The header accepts ASCII whitespace and whole-line ``#`` comments between
    fields.  The maximum gray value must be followed by exactly one LF and then
    exactly ``side * side`` raw pixel bytes, so bytes such as 0x23 and 0x0A
    inside the pixel region stay ordinary gray values.  Returns None for any
    tile that is missing pixels or is otherwise not a usable PGM.
    """
    if not isinstance(data, bytes) or len(data) < 4 or data[0:2] != b'P5':
        return None
    size = len(data)
    pos = 2
    if data[pos] not in _PGM_SPACE:
        return None
    numbers = []
    while len(numbers) < 3:
        while pos < size and data[pos] in _PGM_SPACE:
            pos += 1
        if pos >= size:
            return None
        if data[pos] == ord('#'):
            # A comment runs to the end of its line.
            while pos < size and data[pos] != ord('\n'):
                pos += 1
            if pos >= size:
                return None
            continue
        start = pos
        while pos < size and data[pos] not in _PGM_SPACE and data[pos] != ord('#'):
            pos += 1
        token = data[start:pos]
        if len(token) > 6 or not token.isdigit():
            return None
        numbers.append(int(token))
    width, height, maxval = numbers
    if width != side or height != side or maxval != 255:
        return None
    if pos >= size or data[pos] != ord('\n'):
        return None
    pixel_start = pos + 1
    if size - pixel_start != width * height:
        return None
    return memoryview(data)[pixel_start:]


def validate_cutout_request(request):
    """Normalize a parsed /cutout JSON body into (side, cells, box).

    ``cells`` keeps the request's preference order per cell.  Raises
    CutoutError (422) for anything that is not a well-formed request, including
    cells the rectangle never intersects.
    """
    if type(request) is not dict or set(request) != {'side', 'cells', 'box'}:
        raise CutoutError('cutout body must be {side, cells, box}')
    side = request['side']
    if type(side) is not int or not 1 <= side <= CUTOUT_MAX_SIDE:
        raise CutoutError('side must be an integer from 1 to 256')
    raw_cells = request['cells']
    if type(raw_cells) is not list or not raw_cells:
        raise CutoutError('cells must be a non-empty rectangular 2D array')
    columns = None
    cells = []
    total = 0
    for row in raw_cells:
        if type(row) is not list or not row:
            raise CutoutError('cells must be a non-empty rectangular 2D array')
        if columns is None:
            columns = len(row)
        elif len(row) != columns:
            raise CutoutError('cells rows must have equal length')
        normalized_row = []
        for cell in row:
            if type(cell) is not list or not 0 <= len(cell) <= 2:
                raise CutoutError('each cell holds 0 to 2 tile coordinates')
            coords = []
            for coord in cell:
                if type(coord) is not str or not KEY.fullmatch(coord):
                    raise CutoutError('invalid tile coordinate in cell')
                coords.append(coord)
            normalized_row.append(coords)
            total += 1
            if total > CUTOUT_MAX_CELLS:
                raise CutoutError('a cutout covers at most 256 cells')
        cells.append(normalized_row)
    box = request['box']
    if type(box) is not list or len(box) != 4 \
            or any(type(value) is not int for value in box):
        raise CutoutError('box must be [left, top, width, height] integers')
    left, top, width, height = box
    if left < 0 or top < 0 or width <= 0 or height <= 0:
        raise CutoutError('box must have a positive size and non-negative origin')
    if left + width > columns * side or top + height > len(cells) * side:
        raise CutoutError('box lies outside the cell grid')
    if width * height > CUTOUT_MAX_PIXELS:
        raise CutoutError('cutout rectangle exceeds 8 MiB of pixels')
    return side, cells, (left, top, width, height)


def cutout_segments(pixels, side, box):
    """Yield (pixel memoryview, offset, span) pieces in output row order."""
    left, top, width, height = box
    for out_y in range(height):
        row, tile_y = divmod(top + out_y, side)
        out_x = 0
        while out_x < width:
            col, tile_x = divmod(left + out_x, side)
            span = min(side - tile_x, width - out_x)
            tile_pixels = pixels[(row, col)]
            yield tile_pixels, tile_y * side + tile_x, span
            out_x += span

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


class PatchError(Exception):
    """A revision-protocol rejection carrying the HTTP status to return."""

    def __init__(self, status, message, headers=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.headers = headers


def merge_intervals(pairs):
    """Merge half-open [lo, hi) intervals, joining adjacent ranges."""
    ordered = sorted((int(lo), int(hi)) for lo, hi in pairs if int(hi) > int(lo))
    merged = []
    for lo, hi in ordered:
        if merged and lo <= merged[-1][1]:
            if hi > merged[-1][1]:
                merged[-1][1] = hi
        else:
            merged.append([lo, hi])
    return merged


def range_has_new_coverage(intervals, start, end):
    """True if [start, end) touches any byte not inside ``intervals``."""
    pos = start
    for lo, hi in intervals:  # stored sorted and merged
        if hi <= pos:
            continue
        if lo > pos:
            return True
        if hi > pos:
            pos = hi
        if pos >= end:
            return False
    return pos < end


def parse_patch_manifest(raw):
    """Validate a PUT /patch/ID JSON body into normalized items.

    Returns ``{key: {'old', 'new', 'size'}}``.  Raises PatchError(422) for
    any malformed manifest.
    """
    if type(raw) is not dict or not 1 <= len(raw) <= PATCH_MAX_ITEMS:
        raise PatchError(422, 'patch manifest must contain 1-16 coordinates')
    items = {}
    total = 0
    for key, entry in raw.items():
        if type(key) is not str or not KEY.fullmatch(key):
            raise PatchError(422, f'invalid patch coordinate {key!r}')
        if type(entry) is not dict or set(entry) != {'old', 'new', 'size'}:
            raise PatchError(422, f'patch item {key} must be {{old,new,size}}')
        old, new, size = entry['old'], entry['new'], entry['size']
        if type(old) is not str or not re.fullmatch(r'[a-f0-9]{64}', old):
            raise PatchError(422, f'invalid old digest for {key}')
        if type(new) is not str or not re.fullmatch(r'[a-f0-9]{64}', new):
            raise PatchError(422, f'invalid new digest for {key}')
        # bool is a subclass of int; reject it explicitly.
        if type(size) is not int or not 1 <= size <= MAX_TILE:
            raise PatchError(422, f'invalid replacement size for {key}')
        total += size
        if total > PATCH_MAX_TOTAL:
            raise PatchError(422, 'patch total size exceeds 4 MiB')
        items[key] = {'old': old, 'new': new, 'size': size}
    return items


def checked_name(name):
    if type(name) is not str or not NAME.fullmatch(name):
        raise PackageError('invalid version name')
    return name


def checked_view(value):
    if type(value) is not str or not VIEW.fullmatch(value):
        raise PackageError('invalid view identifier')
    return value


def check_required_tiles(required):
    """Validate the recovery station's ``required_tiles`` parameter.

    It is a list (or tuple) of 1-256 distinct ``x/y`` coordinates.  A bare
    string is rejected even though it is iterable, because it would enumerate
    characters rather than coordinates.
    """
    if isinstance(required, str) or not isinstance(required, (list, tuple)):
        raise PackageError('required_tiles must be a list of x/y coordinates')
    count = len(required)
    if not REQUIRED_MIN_TILES <= count <= REQUIRED_MAX_TILES:
        raise PackageError(
            f'required_tiles must contain {REQUIRED_MIN_TILES}-'
            f'{REQUIRED_MAX_TILES} coordinates')
    seen = set()
    for key in required:
        if type(key) is not str or not KEY.fullmatch(key):
            raise PackageError(f'invalid required tile coordinate: {key!r}')
        if key in seen:
            raise PackageError(f'duplicate required tile coordinate: {key}')
        seen.add(key)
    return list(required)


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
    def __init__(self, root, version, before_read=None, initial_pack=None):
        self.root = root
        self.content = Content()
        self.before_read = before_read or (lambda *_: None)
        self.lock = Lock()
        self.used_views = set()
        if initial_pack is not None:
            # Recovery takeover: the package is the verified bytes selected
            # from the archive; publication still mints a brand-new view id.
            initial = initial_pack
        else:
            initial = self._load(version)
        self.active = View(new_view_id(self.used_views), initial)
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

    def current_view(self):
        with self.lock:
            return self.active

    def apply_patch(self, name, items, replacements):
        """Publish the current pack with ``replacements`` overlaid.

        The old digests recorded by the revision must still match the active
        view, and the merged pack must stay within the original pack limits.
        The swap uses the same publication path as activation so in-flight tile
        deliveries and the old rollback entry keep working.
        """
        with self.lock:
            current = self.active
            total = sum(len(data) for _, data in current.pack.tiles.values())
            merged = dict(current.pack.tiles)
            for key, item in items.items():
                entry = current.pack.tiles.get(key)
                if entry is None or entry[0] != item['old']:
                    return Outcome(409, 'patch no longer matches current view',
                                   current.ident)
                total += len(replacements[key]) - len(entry[1])
            if len(merged) > 256 or total > MAX_TOTAL:
                return Outcome(422, 'merged package exceeds size limits',
                               current.ident)
            tiles = dict(merged)
            for key, data in replacements.items():
                digest = hashlib.sha256(data).hexdigest()
                tiles[key] = digest, self.content.intern(digest, data)
            pack = Pack(name, MappingProxyType(tiles))
            view = View(new_view_id(self.used_views), pack)
            self.previous = current
            self.active = view
            self.withdrawn = None
            self.rollback_available = True
            self.epoch += 1
        self._prune()
        return Outcome(200, name, view.ident)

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


class PatchStore:
    """Persistent single-revision slot backed by ``patch_dir``.

    On disk the revision is one atomic ``patch.json`` state file plus one
    fixed-key data file per coordinate holding the replacement bytes at
    their offsets.  Coverage intervals are the commit point: a segment's
    bytes are fsynced before its intervals are published, so a killed
    process either keeps a request's full effect or none of its coverage.
    """

    def __init__(self, directory, origin):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.origin = origin
        self.lock = Lock()
        self.state = None
        self._load()

    # ------------------------------------------------------------ storage
    def _state_path(self):
        return self.dir / PATCH_STATE_FILE

    def _tmp_path(self):
        return self.dir / PATCH_TMP_FILE

    def _data_path(self, key):
        x, y = key.split('/')
        return self.dir / f'patch_{x}_{y}.bin'

    def _fsync_dir(self):
        fd = os.open(self.dir, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _load(self):
        path = self._state_path()
        if not path.is_file():
            self.state = None
            return
        try:
            state = json.loads(path.read_bytes())
        except (ValueError, OSError) as exc:
            raise PackageError(f'unreadable patch state: {exc}') from exc
        if type(state) is not dict or state.get('format') != PATCH_FORMAT:
            raise PackageError('invalid patch state')
        if type(state.get('id')) is not str or not NAME.fullmatch(state['id']):
            raise PackageError('invalid patch id in state')
        items = state.get('items')
        if type(items) is not dict or not 1 <= len(items) <= PATCH_MAX_ITEMS:
            raise PackageError('invalid patch items in state')
        for key, item in items.items():
            if not KEY.fullmatch(key) or type(item) is not dict:
                raise PackageError('invalid patch coordinate in state')
            if not re.fullmatch(r'[a-f0-9]{64}', item.get('old', '')):
                raise PackageError('invalid old digest in state')
            if not re.fullmatch(r'[a-f0-9]{64}', item.get('new', '')):
                raise PackageError('invalid new digest in state')
            if type(item.get('size')) is not int or not 1 <= item['size'] <= MAX_TILE:
                raise PackageError('invalid size in state')
            intervals = item.get('intervals')
            if type(intervals) is not list:
                raise PackageError('invalid intervals in state')
            normalized = []
            for interval in intervals:
                if (type(interval) is not list or len(interval) != 2
                        or type(interval[0]) is not int or type(interval[1]) is not int
                        or interval[0] < 0 or interval[1] > item['size']
                        or interval[0] >= interval[1]):
                    raise PackageError('invalid interval in state')
                normalized.append(interval)
            item['intervals'] = merge_intervals(normalized)
        if type(state.get('adds')) is not int or state['adds'] < 0:
            raise PackageError('invalid coverage counter in state')
        self.state = state

    def _persist(self):
        """Atomically replace patch.json and durably publish the entry."""
        payload = json.dumps(self.state, separators=(',', ':'),
                             sort_keys=True).encode('utf-8')
        tmp = self._tmp_path()
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            view = memoryview(payload)
            done = 0
            while done < len(payload):
                written = os.write(fd, view[done:])
                if written <= 0:
                    raise OSError('short write to patch state')
                done += written
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, self._state_path())
        self._fsync_dir()

    @staticmethod
    def _spec(state):
        return {key: {'old': item['old'], 'new': item['new'], 'size': item['size']}
                for key, item in state['items'].items()}

    # ------------------------------------------------------------ protocol
    def create(self, pid, base, spec):
        with self.lock:
            state = self.state
            if state is not None:
                if state['id'] == pid:
                    if state['base'] == base and self._spec(state) == spec:
                        # Exact retry of the registration: stays 200 even
                        # after the published view has moved on.
                        return 200
                    raise PatchError(409, 'patch id reused with different parameters')
                raise PatchError(409, 'another patch occupies the patch directory')
            view = self.origin.current_view()
            if base != view.ident:
                raise PatchError(409, 'patch base view is not current',
                                 {'X-Tile-View': view.ident})
            for key, item in spec.items():
                entry = view.pack.tiles.get(key)
                if entry is None or entry[0] != item['old']:
                    raise PatchError(409, f'old digest mismatch for coordinate {key}')
            self.state = {
                'format': PATCH_FORMAT,
                'id': pid,
                'base': base,
                'adds': 0,
                'items': {
                    key: {'old': item['old'], 'new': item['new'],
                          'size': item['size'], 'intervals': []}
                    for key, item in spec.items()
                },
            }
            self._persist()
            return 201

    def check_segment(self, pid, key, at, length):
        """Validate a segment request before its body is read off the wire."""
        with self.lock:
            state = self.state
            if state is None or state['id'] != pid:
                raise PatchError(404, 'patch not found')
            item = state['items'].get(key)
            if item is None:
                raise PatchError(422, 'coordinate is not part of this patch')
            if (type(at) is not int or at < 0 or type(length) is not int
                    or length <= 0 or at + length > item['size']):
                raise PatchError(422, 'segment range is invalid')

    def write_segment(self, pid, key, at, body):
        length = len(body)
        with self.lock:
            state = self.state
            if state is None or state['id'] != pid:
                raise PatchError(404, 'patch not found')
            item = state['items'].get(key)
            if item is None:
                raise PatchError(422, 'coordinate is not part of this patch')
            size = item['size']
            if at < 0 or length == 0 or at + length > size:
                raise PatchError(422, 'segment range is invalid')
            intervals = item['intervals']
            # Any disagreement with already confirmed bytes rejects the whole
            # request, including a disjoint tail that would add coverage.
            path = self._data_path(key)
            for lo, hi in intervals:
                overlap_lo = max(at, lo)
                overlap_hi = min(at + length, hi)
                if overlap_lo >= overlap_hi:
                    continue
                try:
                    with open(path, 'rb') as stream:
                        stream.seek(overlap_lo)
                        stored = stream.read(overlap_hi - overlap_lo)
                except OSError as exc:
                    raise PatchError(500, 'patch storage failure') from exc
                incoming = body[overlap_lo - at:overlap_hi - at]
                if stored != incoming:
                    raise PatchError(409, 'segment conflicts with confirmed bytes')
            adds_coverage = range_has_new_coverage(intervals, at, at + length)
            if adds_coverage and state['adds'] >= PATCH_MAX_ADDS:
                raise PatchError(507, 'maximum of 64 coverage additions reached')
            # Persist the bytes first (and fsync), then publish coverage.
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
            try:
                view = memoryview(body)
                done = 0
                while done < length:
                    written = os.pwrite(fd, view[done:], at + done)
                    if written <= 0:
                        raise OSError('short pwrite')
                    done += written
                os.fsync(fd)
            finally:
                os.close(fd)
            item['intervals'] = merge_intervals(intervals + [[at, at + length]])
            if adds_coverage:
                state['adds'] += 1
            self._persist()
            return 204

    def description(self, pid):
        with self.lock:
            state = self.state
            if state is None or state['id'] != pid:
                raise PatchError(404, 'patch not found')
            return {key: [list(interval) for interval in item['intervals']]
                    for key, item in state['items'].items()}

    def delete(self, pid):
        with self.lock:
            state = self.state
            if state is None or state['id'] != pid:
                raise PatchError(404, 'patch not found')
            for key in state['items']:
                try:
                    self._data_path(key).unlink()
                except FileNotFoundError:
                    pass
            for path in (self._state_path(), self._tmp_path()):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
            self.state = None
            self._fsync_dir()
            return 204

    def apply(self, pid, name):
        with self.lock:
            state = self.state
            if state is None or state['id'] != pid:
                raise PatchError(404, 'patch not found')
            items = state['items']
            for key, item in items.items():
                if item['intervals'] != [[0, item['size']]]:
                    raise PatchError(422, f'coverage incomplete for coordinate {key}')
            replacements = {}
            for key, item in items.items():
                try:
                    data = self._data_path(key).read_bytes()
                except OSError as exc:
                    raise PatchError(422, f'replacement bytes missing for {key}') from exc
                if len(data) != item['size']:
                    raise PatchError(422, f'replacement size mismatch for {key}')
                if hashlib.sha256(data).hexdigest() != item['new']:
                    raise PatchError(422, f'replacement digest mismatch for {key}')
                replacements[key] = data
            # Publication re-checks the old digests against the view it swaps
            # in, atomically with the switch.
            return self.origin.apply_patch(name, items, replacements)


class ArchiveError(Exception):
    """An archive-protocol rejection carrying the HTTP status to return."""

    def __init__(self, status, message, headers=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.headers = headers


class ArchiveStore:
    """Crash-safe, content-addressed store of the two newest sealed views.

    Disk layout (all inside ``archive_dir``)::

        archive-state.json        # atomic commit point: <=2 retained records
        blobs/<sha256>           # exact tile bytes, shared by digest
        tmp/<digest>.<rand>.tmp  # staging for a seal in progress

    A seal stages only digests that are not already stored, runs the
    ``before_seal`` notification before publishing, promotes the blobs and
    then replaces ``archive-state.json`` atomically with the retained set
    trimmed to the two newest distinct view identifiers.  Claimability is
    determined solely by the committed state, so a seal whose receipt was
    never returned is either fully committed (state rename landed) or
    completely absent; a partial new seal can never be selected.
    """

    def __init__(self, directory, before_seal=None):
        self.dir = Path(directory)
        self.blob_dir = self.dir / ARCHIVE_BLOB_DIR
        self.tmp_dir = self.dir / ARCHIVE_TMP_DIR
        self.dir.mkdir(parents=True, exist_ok=True)
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / ARCHIVE_STATE_FILE
        # state_lock guards the committed state and the retry index.
        self.state_lock = Lock()
        # seal_lock makes actual seal operations mutually exclusive; retries
        # of retained identifiers do not need it.
        self.seal_lock = Lock()
        self.before_seal = before_seal or (lambda view_ident: None)
        self.state = self._load_state()
        self.retry = {record['view']: record for record in self.state['seals']}
        # Remove leftovers of seals killed before their commit point and drop
        # blobs that no committed record references.
        self._clean_staging()
        self._garbage_collect()

    # ------------------------------------------------------------ persistence
    @staticmethod
    def _fsync_dir(path):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _load_state(self):
        if not self.state_path.is_file():
            return {'format': ARCHIVE_FORMAT, 'next_seq': 0, 'seals': []}
        try:
            raw = self.state_path.read_bytes()
            state = json.loads(raw)
        except (ValueError, UnicodeError, OSError) as exc:
            raise PackageError(f'unreadable archive state: {exc}') from exc
        if type(state) is not dict or state.get('format') != ARCHIVE_FORMAT:
            raise PackageError('invalid archive state format')
        next_seq = state.get('next_seq')
        raw_seals = state.get('seals')
        if type(next_seq) is not int or next_seq < 0 \
                or type(raw_seals) is not list:
            raise PackageError('invalid archive state')
        records = []
        seen_views = set()
        for rec in raw_seals:
            if type(rec) is not dict:
                raise PackageError('invalid archive seal record')
            seq, view, version, tiles = (
                rec.get('seq'), rec.get('view'), rec.get('version'),
                rec.get('tiles'))
            if type(seq) is not int or seq <= 0 \
                    or type(view) is not str or not VIEW.fullmatch(view) \
                    or type(version) is not str or not NAME.fullmatch(version) \
                    or type(tiles) is not dict or not 1 <= len(tiles) <= 256:
                raise PackageError('invalid archive seal record')
            normalized_tiles = {}
            for key, digest in tiles.items():
                if type(key) is not str or not KEY.fullmatch(key) \
                        or type(digest) is not str \
                        or not re.fullmatch(r'[a-f0-9]{64}', digest):
                    raise PackageError('invalid archived tile manifest')
                normalized_tiles[key] = digest
            if view in seen_views:
                raise PackageError('duplicate archived view identifier')
            seen_views.add(view)
            records.append({'seq': seq, 'view': view, 'version': version,
                            'tiles': normalized_tiles})
        records.sort(key=lambda record: record['seq'])
        if records and records[-1]['seq'] > next_seq:
            raise PackageError('archive sequence counter is inconsistent')
        # The commit always trims to two in one replace; reconcile any odd
        # remnant defensively by keeping the newest records.
        if len(records) > ARCHIVE_MAX_RETAINED:
            records = records[-ARCHIVE_MAX_RETAINED:]
        return {'format': ARCHIVE_FORMAT, 'next_seq': next_seq,
                'seals': records}

    def _persist_state(self, state):
        payload = json.dumps(state, separators=(',', ':'),
                             sort_keys=True).encode('utf-8')
        tmp_path = self.tmp_dir / (
            f'state.{os.getpid()}.{secrets.token_hex(6)}.json.tmp')
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            view = memoryview(payload)
            done = 0
            while done < len(payload):
                written = os.write(fd, view[done:])
                if written <= 0:
                    raise OSError('short write to archive state')
                done += written
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_path, self.state_path)
        self._fsync_dir(self.dir)

    def _clean_staging(self):
        """Delete every staging file left by a killed or failed seal."""
        try:
            entries = list(self.tmp_dir.iterdir())
        except OSError:
            return
        for path in entries:
            try:
                if path.is_file() or path.is_symlink():
                    path.unlink()
            except FileNotFoundError:
                pass

    def _referenced_digests(self, records):
        referenced = set()
        for record in records:
            referenced.update(record['tiles'].values())
        return referenced

    def _garbage_collect(self):
        referenced = self._referenced_digests(self.state['seals'])
        removed = False
        try:
            entries = list(self.blob_dir.iterdir())
        except OSError:
            return
        for path in entries:
            try:
                if path.is_file() and path.name not in referenced:
                    path.unlink()
                    removed = True
            except FileNotFoundError:
                pass
        if removed:
            self._fsync_dir(self.blob_dir)

    def _discard_staged(self, staged):
        for _digest, path in staged:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                pass

    # ------------------------------------------------------------ sealing
    def seal(self, expected, origin):
        """Seal the view current at call start, or replay a retained receipt.

        Returns an ``Outcome`` for the HTTP layer.  Raises ``ArchiveError``
        with the HTTP status for a protocol rejection or storage failure.
        """
        # Retry of a still-retained identifier gets the identical receipt
        # first: no new sequence, no state write and no reordering, even when
        # the live current view has moved on or another seal is active.
        with self.state_lock:
            record = self.retry.get(expected)
        if record is not None:
            return Outcome(200, record['version'], record['view'])

        if not self.seal_lock.acquire(blocking=False):
            raise ArchiveError(409, 'another archive seal is in progress')
        staged = []
        try:
            # Snapshot the immutable publication under the publication lock,
            # then do all slow IO and the callback without holding it so tile
            # reads and legal activations keep completing during the seal.
            with origin.lock:
                current = origin.active
                if expected != current.ident:
                    with self.state_lock:
                        record = self.retry.get(expected)
                    if record is not None:
                        return Outcome(200, record['version'], record['view'])
                    raise ArchiveError(
                        409,
                        'expected view is not the current view and is not retained')
                view_ident = current.ident
                version = current.pack.version
                entries = list(current.pack.tiles.items())

            # Stage every digest that is not already in the content store.
            pending = {}
            for key, (digest, data) in entries:
                if type(digest) is not str or not re.fullmatch(
                        r'[a-f0-9]{64}', digest):
                    raise ArchiveError(500, f'sealed tile {key} has a bad digest')
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ArchiveError(500, f'sealed tile {key} fails its digest')
                if digest not in pending and not (self.blob_dir / digest).is_file():
                    pending[digest] = data
            for digest, data in pending.items():
                tmp_path = self.tmp_dir / (
                    f'{digest}.{os.getpid()}.{secrets.token_hex(6)}.tmp')
                fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT
                             | os.O_EXCL, 0o644)
                try:
                    view = memoryview(data)
                    done = 0
                    while done < len(data):
                        written = os.write(fd, view[done:])
                        if written <= 0:
                            raise OSError('short write to archive blob')
                        done += written
                    os.fsync(fd)
                finally:
                    os.close(fd)
                staged.append((digest, tmp_path))

            # Notification hook: this point is before the new seal is
            # committed and therefore before the recovery station can claim
            # it.  If the process is terminated here, only the previous
            # committed seals remain recoverable.
            self.before_seal(view_ident)

            # Promote staged bytes into the content-addressed store.
            for digest, tmp_path in staged:
                final_path = self.blob_dir / digest
                if not final_path.exists():
                    os.replace(tmp_path, final_path)
                else:
                    self._discard_staged([(digest, tmp_path)])
            if staged:
                self._fsync_dir(self.blob_dir)

            # Single commit point: append, keep the two newest distinct view
            # records and atomically publish the new state.
            with self.state_lock:
                next_seq = self.state['next_seq'] + 1
                new_record = {
                    'seq': next_seq,
                    'view': view_ident,
                    'version': version,
                    'tiles': {key: digest for key, (digest, _data) in entries},
                }
                seals = (self.state['seals'] + [new_record])[
                    -ARCHIVE_MAX_RETAINED:]
                new_state = {'format': ARCHIVE_FORMAT,
                             'next_seq': next_seq, 'seals': seals}
                self._persist_state(new_state)
                self.state = new_state
                self.retry = {rec['view']: rec for rec in seals}
                # Rotate out blobs belonging to evicted seals.
                referenced = self._referenced_digests(seals)
                for path in self.blob_dir.iterdir():
                    try:
                        if path.is_file() and path.name not in referenced:
                            path.unlink()
                    except FileNotFoundError:
                        pass
                self._fsync_dir(self.blob_dir)
            return Outcome(200, version, view_ident)
        except ArchiveError:
            self._discard_staged(staged)
            raise
        except Exception as exc:
            self._discard_staged(staged)
            raise ArchiveError(500, f'archive seal failed: {exc}') from exc
        finally:
            self.seal_lock.release()

    # ------------------------------------------------------------ recovery
    def select(self, required):
        """Select the newest intact retained seal covering every coordinate.

        Returns ``(record, Pack)``.  Newer records that lack a required
        coordinate or fail byte/digest verification are skipped; packages are
        never combined across seals.  Raises ``PackageError`` when no
        qualified seal exists.
        """
        with self.state_lock:
            candidates = list(reversed(self.state['seals']))
        for record in candidates:
            if any(key not in record['tiles'] for key in required):
                continue
            pack = self._load_record_pack(record)
            if pack is not None:
                return record, pack
        raise PackageError(
            'no retained archive is complete and covers all required tiles')

    def _load_record_pack(self, record):
        tiles = {}
        for key, digest in record['tiles'].items():
            path = self.blob_dir / digest
            try:
                if path.is_symlink() or not path.is_file():
                    return None
                data = path.read_bytes()
            except OSError:
                return None
            if hashlib.sha256(data).hexdigest() != digest:
                return None
            tiles[key] = digest, data
        return Pack(record['version'], MappingProxyType(tiles))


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
        path = unquote(endpoint.path)
        if path.startswith('/patch/'):
            self.handle_patch_get(path, endpoint.query)
            return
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
        path = unquote(endpoint.path)
        if path.startswith('/patch/'):
            self.handle_patch_post(path, endpoint.query)
            return
        if path == '/cutout':
            self.handle_cutout(endpoint.query)
            return
        if path == '/archive':
            self.handle_archive(endpoint.query)
            return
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

    # ------------------------------------------------------------- archive
    def handle_archive(self, query):
        store = getattr(self.server, 'archive', None)
        if store is None:
            self.text(404, 'archive support is disabled')
            return
        # The seal request is bodyless, like activation and rollback.
        if self.headers.get('Transfer-Encoding') \
                or self.headers.get('Content-Length', '0') != '0':
            self.close_connection = True
            self.text(400, '/archive does not accept a body')
            return
        try:
            try:
                parsed = parse_qs(query, keep_blank_values=True,
                                  max_num_fields=1, strict_parsing=True)
            except ValueError as exc:
                raise PackageError(str(exc)) from exc
            if set(parsed) != {'expected'} or len(parsed['expected']) != 1:
                raise PackageError('archive requires exactly one expected view')
            expected = checked_view(parsed['expected'][0])
        except PackageError as exc:
            self.text(422, str(exc))
            return
        try:
            outcome = store.seal(expected, self.server.origin)
        except ArchiveError as exc:
            self.text(exc.status, exc.message, exc.headers)
            return
        except Exception as exc:  # never let a worker thread die without a reply
            self.log_error('archive seal failure: %r', exc)
            self.text(500, 'archive seal failed')
            return
        headers = {'X-Tile-View': outcome.view} \
            if outcome.status == 200 and outcome.view else None
        self.text(outcome.status, outcome.body, headers)

    # ------------------------------------------------------------- cutout
    def handle_cutout(self, query):
        if query:
            self.text(422, 'cutout does not accept query parameters')
            return
        if self.headers.get('Transfer-Encoding'):
            self.close_connection = True
            self.text(422, 'chunked bodies are not supported')
            return
        declared = self.headers.get('Content-Length')
        if declared is None or not re.fullmatch(r'[0-9]+', declared):
            self.close_connection = True
            self.text(422, 'Content-Length is required')
            return
        length = int(declared)
        if not 1 <= length <= CUTOUT_MAX_BODY:
            self.text(422, 'cutout body must be 1 to 32 KiB')
            return
        try:
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise CutoutError('truncated cutout body', close=True)
            try:
                request = json.loads(raw)
            except (ValueError, UnicodeError, RecursionError) as exc:
                raise CutoutError('invalid cutout JSON') from exc
            side, cells, box = validate_cutout_request(request)
            left, top, width, height = box

            # Acquire one immutable view for the whole delivery.  The pack
            # stays reachable even if an activation swaps the publication
            # while the response body is still being streamed.
            with self.server.origin.lock:
                view = self.server.origin.active
                pack = view.pack

            selected = {}
            rows = len(cells)
            columns = len(cells[0])
            row_lo = top // side
            row_hi = (top + height - 1) // side
            col_lo = left // side
            col_hi = (left + width - 1) // side
            for row in range(rows):
                if not row_lo <= row <= row_hi:
                    continue
                for col in range(columns):
                    if not col_lo <= col <= col_hi:
                        continue
                    entry = None
                    for key in cells[row][col]:
                        candidate = pack.tiles.get(key)
                        if candidate is None:
                            continue
                        pixel_view = parse_pgm_pixels(candidate[1], side)
                        if pixel_view is not None:
                            entry = pixel_view
                            break
                    if entry is None:
                        raise CutoutError(
                            f'no usable tile for intersecting cell {col}/{row}')
                    selected[(row, col)] = entry

            header = f'P5\n{width} {height}\n255\n'.encode('ascii')
            # First pass: determine the complete-body digest without keeping
            # any output pixels in memory, so the headers can carry the exact
            # length and ETag before the second pass streams the body.
            hasher = hashlib.sha256()
            hasher.update(header)
            pixel_count = 0
            for pixels, offset, span in cutout_segments(selected, side, box):
                hasher.update(pixels[offset:offset + span])
                pixel_count += span

            body_length = len(header) + pixel_count
            self.send_response(200)
            self.send_header('Content-Length', str(body_length))
            self.send_header('Content-Type', 'image/x-portable-graymap')
            self.send_header('ETag', f'"{hasher.hexdigest()}"')
            self.send_header('X-Tile-View', view.ident)
            self.end_headers()

            # Second pass: stream fixed-size chunks straight from the verified
            # tile bytes; no full rectangle is ever materialized.
            self.wfile.write(header)
            chunk = bytearray(CUTOUT_CHUNK)
            filled = 0
            for pixels, offset, span in cutout_segments(selected, side, box):
                remaining = span
                while remaining:
                    take = min(remaining, CUTOUT_CHUNK - filled)
                    chunk[filled:filled + take] = pixels[offset:offset + take]
                    filled += take
                    offset += take
                    remaining -= take
                    if filled == CUTOUT_CHUNK:
                        self.wfile.write(chunk)
                        filled = 0
            if filled:
                self.wfile.write(chunk[:filled])
        except CutoutError as exc:
            if exc.close:
                self.close_connection = True
            try:
                self.text(exc.status, exc.message)
            except OSError:
                self.close_connection = True
        except OSError as exc:
            # A client pausing or abandoning the body is a transport failure,
            # not a malformed request; never emit a second response.
            self.close_connection = True
            self.log_error('cutout stream failure: %r', exc)

    # ------------------------------------------------------------ revisions
    def do_PUT(self):
        endpoint = urlsplit(self.path)
        path = unquote(endpoint.path)
        if not path.startswith('/patch/'):
            self.text(404, 'unknown endpoint')
            return
        self.handle_patch_put(path, endpoint.query)

    def do_DELETE(self):
        endpoint = urlsplit(self.path)
        path = unquote(endpoint.path)
        if not path.startswith('/patch/'):
            self.text(404, 'unknown endpoint')
            return
        self.handle_patch_delete(path)

    def patch_store_or_404(self):
        store = getattr(self.server, 'patch', None)
        if store is None:
            self.text(404, 'patch support is disabled')
        return store

    @staticmethod
    def _patch_segments(path):
        rest = path[len('/patch/'):]
        return [segment for segment in rest.split('/') if segment != '']

    def _patch_query(self, query, fields):
        try:
            parsed = parse_qs(query, keep_blank_values=True, max_num_fields=len(fields) + 1)
        except ValueError as exc:
            raise PatchError(422, str(exc)) from exc
        if parsed.keys() != set(fields) or any(len(value) != 1 for value in parsed.values()):
            raise PatchError(422, f'expected query field(s) {", ".join(fields)}')
        return {field: parsed[field][0] for field in fields}

    def _send_patch_error(self, exc):
        # Validation can reject a request before its body is consumed.  Drain
        # a length-declared body so the keep-alive connection stays in sync;
        # close it when the body is chunked, truncated or unreadable.
        cl = self.headers.get('Content-Length')
        has_body = bool(self.headers.get('Transfer-Encoding')) or (
            cl is not None and re.fullmatch(r'[0-9]+', cl) and int(cl) > 0)
        if has_body and not getattr(self, '_patch_body_consumed', False):
            if self.headers.get('Transfer-Encoding') or cl is None \
                    or not re.fullmatch(r'[0-9]+', cl):
                self.close_connection = True
            else:
                remaining = int(cl)
                try:
                    while remaining > 0:
                        chunk = self.rfile.read(min(remaining, 65536))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                except OSError:
                    remaining = 1
                if remaining:
                    self.close_connection = True
                self._patch_body_consumed = True
        try:
            self.text(exc.status, exc.message, exc.headers)
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def _read_exact(self, length):
        try:
            body = self.rfile.read(length)
        except (OSError, TimeoutError) as exc:
            raise PatchError(422, 'truncated request body') from exc
        if len(body) != length:
            raise PatchError(422, 'truncated request body')
        return body

    def _declared_length(self):
        if self.headers.get('Transfer-Encoding'):
            raise PatchError(422, 'chunked bodies are not supported')
        declared = self.headers.get('Content-Length')
        if declared is None or not re.fullmatch(r'[0-9]+', declared):
            raise PatchError(422, 'Content-Length is required')
        return int(declared)

    def handle_patch_put(self, path, query):
        store = self.patch_store_or_404()
        if store is None:
            return
        self._patch_body_consumed = False
        segments = self._patch_segments(path)
        try:
            if len(segments) == 1:
                pid = checked_name(segments[0])
                params = self._patch_query(query, ('base',))
                base = checked_view(params['base'])
                length = self._declared_length()
                if length <= 0 or length > PATCH_MANIFEST_LIMIT:
                    raise PatchError(422, 'invalid patch manifest length')
                raw = self._read_exact(length)
                self._patch_body_consumed = True
                try:
                    manifest = json.loads(raw)
                except (ValueError, UnicodeError) as exc:
                    raise PatchError(422, 'invalid patch manifest JSON') from exc
                spec = parse_patch_manifest(manifest)
                status = store.create(pid, base, spec)
                self.send(status, b'', 'application/json')
                return
            if len(segments) == 3:
                pid, x, y = segments
                pid = checked_name(pid)
                key = f'{x}/{y}'
                if not KEY.fullmatch(key):
                    raise PatchError(422, 'invalid tile coordinate')
                params = self._patch_query(query, ('at',))
                if not re.fullmatch(r'[0-9]+', params['at']):
                    raise PatchError(422, 'invalid offset')
                at = int(params['at'])
                length = self._declared_length()
                if length <= 0:
                    raise PatchError(422, 'segment body must be non-empty')
                # Range is checked against committed metadata before reading
                # the body so an absurd Content-Length is never buffered.
                store.check_segment(pid, key, at, length)
                body = self._read_exact(length)
                self._patch_body_consumed = True
                status = store.write_segment(pid, key, at, body)
                self.send(status, b'', 'application/json')
                return
            raise PatchError(422, 'invalid patch path')
        except PatchError as exc:
            self._send_patch_error(exc)
        except PackageError as exc:
            self._send_patch_error(PatchError(422, str(exc)))
        except Exception as exc:  # never let a worker thread die without a reply
            self._send_patch_error(PatchError(500, 'patch operation failed'))
            self.log_error('patch failure: %r', exc)

    def handle_patch_get(self, path, query):
        store = self.patch_store_or_404()
        if store is None:
            return
        segments = self._patch_segments(path)
        try:
            if len(segments) != 1 or query:
                raise PatchError(422, 'invalid patch request')
            pid = checked_name(segments[0])
            description = store.description(pid)
            payload = json.dumps(description, separators=(',', ':')).encode('utf-8')
            self.send(200, payload, 'application/json')
        except PatchError as exc:
            self._send_patch_error(exc)
        except PackageError as exc:
            self._send_patch_error(PatchError(422, str(exc)))
        except Exception as exc:
            self._send_patch_error(PatchError(500, 'patch operation failed'))
            self.log_error('patch failure: %r', exc)

    def handle_patch_delete(self, path):
        store = self.patch_store_or_404()
        if store is None:
            return
        segments = self._patch_segments(path)
        try:
            if len(segments) != 1:
                raise PatchError(422, 'invalid patch path')
            pid = checked_name(segments[0])
            status = store.delete(pid)
            self.send(status, b'', 'application/json')
        except PatchError as exc:
            self._send_patch_error(exc)
        except PackageError as exc:
            self._send_patch_error(PatchError(422, str(exc)))
        except Exception as exc:
            self._send_patch_error(PatchError(500, 'patch operation failed'))
            self.log_error('patch failure: %r', exc)

    def handle_patch_post(self, path, query):
        store = self.patch_store_or_404()
        if store is None:
            return
        segments = self._patch_segments(path)
        try:
            if len(segments) != 2 or segments[1] != 'apply':
                raise PatchError(422, 'unknown patch action')
            pid = checked_name(segments[0])
            params = self._patch_query(query, ('version',))
            name = checked_name(params['version'])
            if self.headers.get('Transfer-Encoding') or self.headers.get('Content-Length', '0') != '0':
                self.close_connection = True
                raise PatchError(422, 'apply requires an empty body')
            outcome = store.apply(pid, name)
            headers = {'X-Tile-View': outcome.view} if outcome.view else None
            self.text(outcome.status, outcome.body, headers)
        except PatchError as exc:
            self._send_patch_error(exc)
        except PackageError as exc:
            self._send_patch_error(PatchError(422, str(exc)))
        except Exception as exc:
            self._send_patch_error(PatchError(500, 'patch operation failed'))
            self.log_error('patch failure: %r', exc)

    def log_message(self, *args):
        pass


def server(root, version, port=0, before_tile=None, before_read=None,
           patch_dir=None, archive_dir=None, before_seal=None,
           required_tiles=None):
    if root is not None and not isinstance(root, Path):
        root = Path(root)
    if version is None:
        # Recovery takeover: no source pack is needed; the selected archive
        # becomes the active publication under a freshly minted view id.
        if archive_dir is None:
            raise PackageError('recovery takeover requires archive_dir')
        required = check_required_tiles(required_tiles)
        archive = ArchiveStore(archive_dir, before_seal=before_seal)
        _record, pack = archive.select(required)
        origin = Origin(root, None, before_read=before_read, initial_pack=pack)
    else:
        origin = Origin(root, version, before_read=before_read)
        archive = (ArchiveStore(archive_dir, before_seal=before_seal)
                   if archive_dir is not None else None)
    http = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    http.origin = origin
    http.before_tile = before_tile or (lambda *_: None)
    http.patch = PatchStore(patch_dir, origin) if patch_dir is not None else None
    http.archive = archive
    return http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('version', nargs='?', default=None)
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--patch-dir', type=Path, default=None,
                        help='directory holding persistent revision state')
    parser.add_argument('--archive-dir', type=Path, default=None,
                        help='directory holding sealed view archives')
    parser.add_argument('--required-tiles', default=None,
                        help='comma-separated x/y coordinates for recovery '
                             'takeover (implies version None)')
    args = parser.parse_args()
    if args.required_tiles is not None:
        required = [item for item in args.required_tiles.split(',') if item]
        http = server(args.root, None, args.port,
                      archive_dir=args.archive_dir, required_tiles=required)
    else:
        if not args.version:
            parser.error('INITIAL_VERSION is required unless '
                         '--required-tiles is given')
        http = server(args.root, args.version, args.port,
                      patch_dir=args.patch_dir, archive_dir=args.archive_dir)
    with http:
        print(f'Listening at 127.0.0.1:{http.server_port}', flush=True)
        http.serve_forever()


if __name__ == '__main__':
    main()
