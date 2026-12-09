"""Serve immutable map tile generations through a live HTTP origin."""
import argparse
import base64
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import queue
import re
import secrets
import selectors
import socket as socket_module
import string
import time
from threading import Lock, local, Thread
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

# Intake protection (POST /intake) protocol.
INTAKE_GUARD_SECONDS = 1.0
INTAKE_IDLE_SECONDS = 6.0
INTAKE_CUTOUT_SLOTS = 2
INTAKE_WORKERS = 10
INTAKE_READ_CHUNK = 65536

# Sync journal (GET /sync?from=VIEW) catch-up protocol.
JOURNAL_STATE_FILE = 'journal-state.json'
JOURNAL_BLOB_DIR = 'blobs'
JOURNAL_TMP_DIR = 'tmp'
JOURNAL_FORMAT = 1
# Only the two newest transitions stay claimable; the base snapshot is the
# full pack at the start of the oldest retained transition.
JOURNAL_MAX_TRANSITIONS = 2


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
    def __init__(self, root, version, before_read=None, initial_pack=None,
                 initial_view_id=None):
        self.root = root
        self.content = Content()
        self.before_read = before_read or (lambda *_: None)
        self.lock = Lock()
        self.used_views = set()
        # Optional SyncJournal; when set, every successful publication appends
        # a durable view-to-view transition through it.
        self.journal = None
        if initial_pack is not None:
            # Recovery takeover: the package is the verified bytes selected
            # from the archive (or reconstructed from the sync journal);
            # publication normally mints a brand-new view id, while journal
            # recovery passes the persisted identifier so cursors survive.
            initial = initial_pack
        else:
            initial = self._load(version)
        view_ident = initial_view_id or new_view_id(self.used_views)
        self.used_views.add(view_ident)
        self.active = View(view_ident, initial)
        self.previous = None
        self.withdrawn = None
        self.rollback_available = False
        self.epoch = 0

    def _record_journal(self, old_view, new_view):
        journal = self.journal
        if journal is not None:
            journal.record_transition(old_view, new_view)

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
        # Durable journal commit before the success receipt is returned: a
        # receipted publication is always recoverable with its exact view id.
        self._record_journal(previous, view)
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
        self._record_journal(withdrawn, view)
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
        self._record_journal(current, view)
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


def coord_sort_key(key):
    """Numeric ``x/y`` ordering for deterministic change-object keys."""
    x, y = key.split('/')
    return int(x), int(y)


def diff_byte_runs(old, new):
    """Group contiguous differing byte positions into ``(offset, bytes)`` runs.

    Both buffers must have the same length.  A tile that changes one
    contiguous 4 KiB region yields exactly one 4 KiB run regardless of the
    region's alignment to filesystem blocks.
    """
    runs = []
    n = len(old)
    i = 0
    while i < n:
        if old[i] == new[i]:
            i += 1
            continue
        start = i
        while i < n and old[i] != new[i]:
            i += 1
        runs.append((start, bytes(new[start:i])))
    return runs


class SyncJournal:
    """Crash-safe journal of view-to-view transitions behind ``GET /sync``.

    Disk layout (all inside ``journal_dir``)::

        journal-state.json   # atomic commit point: base manifest + <=2 transitions
        blobs/<sha256>       # full tile bytes: base snapshot tiles and full changes
        tmp/                 # staging files (always cleaned on open)

    Each transition records the exact coordinate diff between its endpoint
    packs.  Modified equal-length tiles are stored as compact forward
    byte-run deltas embedded in the state; tiles whose diff is not compact
    (added coordinates, length changes, fully rewritten tiles) are stored as
    content-addressed full blobs.  The state replace commits the new current
    view identity together with the new transition and the rotated base in
    one atomic step, so after ``SIGKILL`` and reopen the recovered map, view
    identifiers and catch-up history always describe one complete result.

    The journal keeps the two newest transitions.  Its base snapshot is the
    full pack at the ``from`` view of the oldest retained transition, which
    lets every retained change be reconstructed and every current tile be
    served after the original source root has been moved away.
    """

    def __init__(self, directory):
        self.dir = Path(directory)
        self.blob_dir = self.dir / JOURNAL_BLOB_DIR
        self.tmp_dir = self.dir / JOURNAL_TMP_DIR
        self.dir.mkdir(parents=True, exist_ok=True)
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / JOURNAL_STATE_FILE
        self.lock = Lock()
        # A journal without a committed state is bootstrapped from root/version
        # by the server; an existing state is the sole recovery source.
        self.fresh = not self.state_path.is_file()
        if self.fresh:
            self.state = {
                'format': JOURNAL_FORMAT, 'next_seq': 0,
                'current': None, 'base': None, 'transitions': [],
            }
            # No committed state means every blob left behind by a bootstrap
            # killed before its state replace is unreferenced garbage.
            self._clean_staging()
            try:
                for path in self.blob_dir.iterdir():
                    if path.is_file() or path.is_symlink():
                        path.unlink()
            except FileNotFoundError:
                pass
        else:
            self.state = self._load_state()
            self._clean_staging()
            self._garbage_collect(self.state)

    # ------------------------------------------------------------ persistence
    @staticmethod
    def _fsync_dir(path):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _valid_endpoint(value):
        return (type(value) is dict
                and type(value.get('seq')) is int and value['seq'] >= 0
                and type(value.get('view')) is str and bool(VIEW.fullmatch(value['view']))
                and type(value.get('version')) is str
                and bool(NAME.fullmatch(value['version'])))

    @staticmethod
    def _valid_base(value):
        if type(value) is not dict \
                or type(value.get('view')) is not str \
                or not VIEW.fullmatch(value['view']) \
                or type(value.get('version')) is not str \
                or not NAME.fullmatch(value['version']):
            return False
        tiles = value.get('tiles')
        if type(tiles) is not dict or not 1 <= len(tiles) <= 256:
            return False
        for key, digest in tiles.items():
            if type(key) is not str or not KEY.fullmatch(key) \
                    or type(digest) is not str \
                    or not re.fullmatch(r'[a-f0-9]{64}', digest):
                return False
        return True

    def _validate_change(self, change):
        if change is None:
            return
        if type(change) is not dict \
                or change.get('kind') not in ('delta', 'full'):
            raise PackageError('invalid journal change encoding')
        digest = change.get('digest')
        size = change.get('size')
        if type(digest) is not str or not re.fullmatch(r'[a-f0-9]{64}', digest):
            raise PackageError('invalid journal change digest')
        if type(size) is not int or not 1 <= size <= MAX_TILE:
            raise PackageError('invalid journal change size')
        if change['kind'] == 'full':
            return
        runs = change.get('runs')
        if type(runs) is not list:
            raise PackageError('invalid journal delta runs')
        for run in runs:
            if type(run) is not list or len(run) != 2:
                raise PackageError('invalid journal delta run')
            offset, encoded = run
            if type(offset) is not int or offset < 0 \
                    or type(encoded) is not str:
                raise PackageError('invalid journal delta run offset')
            try:
                # binascii.Error is a ValueError subclass.
                raw = base64.b64decode(encoded, validate=True)
            except ValueError as exc:
                raise PackageError('invalid journal delta bytes') from exc
            if not raw or offset + len(raw) > size:
                raise PackageError('journal delta run out of range')

    def _load_state(self):
        try:
            raw = self.state_path.read_bytes()
            state = json.loads(raw)
        except (ValueError, UnicodeError, OSError) as exc:
            raise PackageError(f'unreadable journal state: {exc}') from exc
        if type(state) is not dict or state.get('format') != JOURNAL_FORMAT:
            raise PackageError('invalid journal state format')
        next_seq = state.get('next_seq')
        current = state.get('current')
        base = state.get('base')
        raw_transitions = state.get('transitions')
        if type(next_seq) is not int or next_seq < 0 \
                or type(raw_transitions) is not list:
            raise PackageError('invalid journal state')
        if not self._valid_endpoint(current) or not self._valid_base(base):
            raise PackageError('invalid journal current/base record')
        records = []
        for rec in raw_transitions:
            if type(rec) is not dict:
                raise PackageError('invalid journal transition')
            seq, frm, to, version, changes = (
                rec.get('seq'), rec.get('from'), rec.get('to'),
                rec.get('version'), rec.get('changes'))
            if type(seq) is not int or seq <= 0 \
                    or type(frm) is not str or not VIEW.fullmatch(frm) \
                    or type(to) is not str or not VIEW.fullmatch(to) \
                    or frm == to \
                    or type(version) is not str or not NAME.fullmatch(version) \
                    or type(changes) is not dict:
                raise PackageError('invalid journal transition record')
            normalized = {}
            for key, change in changes.items():
                if type(key) is not str or not KEY.fullmatch(key):
                    raise PackageError('invalid journal change coordinate')
                self._validate_change(change)
                normalized[key] = change
            records.append({'seq': seq, 'from': frm, 'to': to,
                            'version': version, 'changes': normalized})
        records.sort(key=lambda record: record['seq'])
        if records and records[-1]['seq'] > next_seq:
            raise PackageError('journal sequence counter is inconsistent')
        if len(records) > JOURNAL_MAX_TRANSITIONS:
            records = records[-JOURNAL_MAX_TRANSITIONS:]
        # The writer commits base == oldest retained from-view; reconcile
        # defensively if an odd remnant is present.
        state['transitions'] = records
        return state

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
                    raise OSError('short write to journal state')
                done += written
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_path, self.state_path)
        self._fsync_dir(self.dir)

    def _clean_staging(self):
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

    def _write_blob(self, digest, data):
        """Store exact tile bytes at ``blobs/<digest>`` if absent."""
        final_path = self.blob_dir / digest
        if final_path.is_file() and not final_path.is_symlink():
            return
        tmp_path = self.tmp_dir / (
            f'{digest}.{os.getpid()}.{secrets.token_hex(6)}.tmp')
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            view = memoryview(data)
            done = 0
            while done < len(data):
                written = os.write(fd, view[done:])
                if written <= 0:
                    raise OSError('short write to journal blob')
                done += written
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_path, final_path)

    def _read_blob(self, digest):
        path = self.blob_dir / digest
        if path.is_symlink() or not path.is_file():
            raise PackageError(f'journal blob missing for {digest}')
        return path.read_bytes()

    def _referenced_digests(self, state):
        referenced = set(state['base']['tiles'].values())
        for rec in state['transitions']:
            for change in rec['changes'].values():
                if type(change) is dict and change.get('kind') == 'full':
                    referenced.add(change['digest'])
        return referenced

    def _garbage_collect(self, state):
        referenced = self._referenced_digests(state)
        removed = False
        try:
            entries = list(self.blob_dir.iterdir())
        except OSError:
            return
        for path in entries:
            try:
                if path.is_file() and not path.is_symlink() \
                        and path.name not in referenced:
                    path.unlink()
                    removed = True
            except FileNotFoundError:
                pass
        if removed:
            self._fsync_dir(self.blob_dir)

    # ------------------------------------------------------------ reconstruction
    def _decode_change(self, change, from_entry):
        """Return the full new tile bytes for one change entry."""
        digest = change['digest']
        size = change['size']
        if change['kind'] == 'full':
            data = self._read_blob(digest)
        else:
            if from_entry is None:
                raise PackageError('journal delta has no base tile')
            old_digest, old_data = from_entry
            if len(old_data) != size:
                raise PackageError('journal delta base length mismatch')
            buffer = bytearray(old_data)
            for offset, encoded in change['runs']:
                raw = base64.b64decode(encoded, validate=True)
                buffer[offset:offset + len(raw)] = raw
            data = bytes(buffer)
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise PackageError('journal reconstructed tile fails verification')
        return data

    def _reconstruct_chain(self, base, transitions):
        """Apply the base snapshot and transitions in order.

        Returns ``[(view_ident, version, {key: (digest, bytes)}), ...]`` with
        one endpoint for the base and one after every transition.
        """
        tiles = {}
        for key, digest in base['tiles'].items():
            data = self._read_blob(digest)
            if hashlib.sha256(data).hexdigest() != digest:
                raise PackageError(f'journal base tile {key} fails digest')
            tiles[key] = digest, data
        endpoints = [(base['view'], base['version'], dict(tiles))]
        for rec in transitions:
            next_tiles = dict(tiles)
            for key, change in rec['changes'].items():
                if change is None:
                    next_tiles.pop(key, None)
                    continue
                data = self._decode_change(change, tiles.get(key))
                next_tiles[key] = change['digest'], data
            tiles = next_tiles
            endpoints.append((rec['to'], rec['version'], dict(tiles)))
        return endpoints

    def _version_for_view(self, state, view_ident):
        for rec in state['transitions']:
            if rec['to'] == view_ident:
                return rec['version']
        if state['base']['view'] == view_ident:
            return state['base']['version']
        raise PackageError('journal rotation base view is unknown')

    # ------------------------------------------------------------ bootstrap / writes
    def bootstrap(self, view):
        """Commit the initial publication as the journal's base snapshot."""
        with self.lock:
            if not self.fresh or self.state_path.is_file():
                # The directory already holds a committed journal; the server
                # uses recovery instead of bootstrapping a second history.
                self.state = self._load_state()
                self.fresh = False
                return
            tiles = view.pack.tiles
            for digest, data in tiles.values():
                if hashlib.sha256(data).hexdigest() != digest:
                    raise PackageError('initial journal tile fails digest')
                self._write_blob(digest, data)
            self._fsync_dir(self.blob_dir)
            state = {
                'format': JOURNAL_FORMAT,
                'next_seq': 0,
                'current': {'seq': 0, 'view': view.ident,
                            'version': view.pack.version},
                'base': {'view': view.ident, 'version': view.pack.version,
                         'tiles': {key: digest
                                   for key, (digest, _data) in tiles.items()}},
                'transitions': [],
            }
            self._persist_state(state)
            self.state = state
            self.fresh = False

    def _encode_change(self, old_entry, new_entry):
        """Build the JSON change encoding for one coordinate diff."""
        if new_entry is None:
            return None
        digest, data = new_entry
        if old_entry is not None and old_entry[0] == digest:
            return _JOURNAL_UNCHANGED
        if old_entry is not None and len(old_entry[1]) == len(data):
            runs = diff_byte_runs(old_entry[1], data)
            run_bytes = sum(len(run_bytes) for _offset, run_bytes in runs)
            if runs and run_bytes < len(data):
                return {
                    'kind': 'delta', 'digest': digest, 'size': len(data),
                    'runs': [[offset, base64.b64encode(run_bytes).decode('ascii')]
                             for offset, run_bytes in runs],
                }
        # Added coordinates, length changes and incompressible rewrites are
        # self-contained full blobs.
        self._write_blob(digest, data)
        return {'kind': 'full', 'digest': digest, 'size': len(data)}

    def record_transition(self, old_view, new_view):
        """Durably append the ``old_view -> new_view`` publication transition.

        The atomic state replace is the commit point: the new current view
        identity and the retained transition history become visible together.
        Returns the committed record.
        """
        with self.lock:
            state = self.state
            seq = state['next_seq'] + 1
            changes = {}
            keys = set(old_view.pack.tiles) | set(new_view.pack.tiles)
            for key in sorted(keys, key=coord_sort_key):
                old_entry = old_view.pack.tiles.get(key)
                new_entry = new_view.pack.tiles.get(key)
                encoded = self._encode_change(old_entry, new_entry)
                if encoded is not _JOURNAL_UNCHANGED:
                    changes[key] = encoded
            self._fsync_dir(self.blob_dir)

            record = {
                'seq': seq, 'from': old_view.ident, 'to': new_view.ident,
                'version': new_view.pack.version, 'changes': changes,
            }
            kept = (state['transitions'] + [record])[-JOURNAL_MAX_TRANSITIONS:]
            new_base = state['base']
            if kept[0]['from'] != state['base']['view']:
                # Retention rotated: materialize the new oldest retained
                # start view (the evicted transition's `to`) as a full base
                # snapshot so the remaining chain stays independently
                # reconstructable after the evicted delta is discarded.
                endpoints = self._reconstruct_chain(
                    state['base'], state['transitions'])
                base_tiles = None
                for view_ident, _version, tiles in endpoints:
                    if view_ident == kept[0]['from']:
                        base_tiles = tiles
                        break
                if base_tiles is None:
                    raise PackageError('journal rotation base is not reconstructable')
                for digest, data in base_tiles.values():
                    self._write_blob(digest, data)
                self._fsync_dir(self.blob_dir)
                new_base = {
                    'view': kept[0]['from'],
                    'version': self._version_for_view(state, kept[0]['from']),
                    'tiles': {key: digest
                              for key, (digest, _data) in base_tiles.items()},
                }
            new_state = {
                'format': JOURNAL_FORMAT,
                'next_seq': seq,
                'current': {'seq': seq, 'view': new_view.ident,
                            'version': new_view.pack.version},
                'base': new_base,
                'transitions': kept,
            }
            self._persist_state(new_state)
            self.state = new_state
            self._garbage_collect(new_state)
            return record

    # ------------------------------------------------------------ protocol / recovery
    def sync(self, from_ident):
        """Resolve ``GET /sync?from=...``.

        Returns ``(kind, payload, current_view_ident)`` where kind is
        ``'current'`` (204), ``'ok'`` (200 with the one next transition) or
        ``'gone'`` (410 for an expired or unknown cursor).  The complete
        payload is materialized here, before the handler writes response
        headers, so a paused socket reader still receives the whole promised
        transition even after later publications rotate it out.
        """
        with self.lock:
            state = self.state
            current_view = state['current']['view']
            if from_ident == current_view:
                return 'current', None, current_view
            transitions = state['transitions']
            for index, rec in enumerate(transitions):
                if rec['from'] != from_ident:
                    continue
                chain = self._reconstruct_chain(
                    state['base'], transitions[:index])
                from_tiles = chain[-1][2]
                changes = {}
                for key in sorted(rec['changes'], key=coord_sort_key):
                    change = rec['changes'][key]
                    if change is None:
                        changes[key] = None
                    else:
                        data = self._decode_change(change, from_tiles.get(key))
                        changes[key] = base64.b64encode(data).decode('ascii')
                payload = {'from': rec['from'], 'to': rec['to'],
                           'changes': changes}
                return 'ok', payload, current_view
            return 'gone', None, current_view

    def recover_views(self):
        """Rebuild ``(current View, previous View or None)`` from the journal.

        View identifiers are the persisted ones, so cursors and the current
        ``X-Tile-View`` survive the restart unchanged.
        """
        with self.lock:
            state = self.state
            endpoints = self._reconstruct_chain(
                state['base'], state['transitions'])
            current_ident = state['current']['view']
            current_endpoint = endpoints[-1]
            if current_endpoint[0] != current_ident:
                raise PackageError('journal current view does not match chain')
            _ident, version, tiles = current_endpoint
            current_pack = Pack(version, MappingProxyType(dict(tiles)))
            current_view = View(current_ident, current_pack)
            previous_view = None
            if len(endpoints) >= 2:
                prev_ident, prev_version, prev_tiles = endpoints[-2]
                previous_pack = Pack(
                    prev_version, MappingProxyType(dict(prev_tiles)))
                previous_view = View(prev_ident, previous_pack)
            return current_view, previous_view

    def known_view_idents(self):
        state = self.state
        idents = {state['current']['view'], state['base']['view']}
        for rec in state['transitions']:
            idents.add(rec['from'])
            idents.add(rec['to'])
        return idents


_JOURNAL_UNCHANGED = object()


class IntakeControl:
    """Shared state behind ``POST /intake?mode=...``.

    The controller owns the guard mode, the cutout delivery slots and the set
    of connections still collecting a cutout body.  Every operation is cheap
    and lock-held only briefly so the selector thread never blocks on it.
    """

    def __init__(self):
        self.lock = Lock()
        self.guard = False
        # Cutout deliveries currently in progress while guard is engaged.  In
        # normal mode no slots are reserved, so this stays zero; switching to
        # guard seeds it with the cutouts already streaming at that instant.
        self.deliveries = 0
        # Connections whose legal /cutout headers arrived but whose body is
        # still incomplete; only these receive the one-second guard deadline.
        self.awaiting = set()
        # Cutout connections whose success response is still draining at the
        # moment of a switch to guard, so they occupy a slot even though they
        # started before the limit existed.
        self.streaming = set()
        # Optional IntakeManager hook invoked (under no lock) after a mode
        # switch so the selector's interest masks can be updated.
        self.on_mode_change = None

    def set_mode(self, mode):
        """Switch modes; return False when the mode is already current.

        Re-selecting the current mode is a no-op, so deadlines already running
        for in-flight requests keep their original expiry.
        """
        affected = []
        with self.lock:
            want_guard = mode == 'guard'
            if want_guard == self.guard:
                return False
            self.guard = want_guard
            if want_guard:
                # New arrivals start their one-second deadline when their legal
                # headers complete; bodies already waiting start it now.
                now = time.monotonic()
                for state in self.awaiting:
                    state.arm_cutout(now + INTAKE_GUARD_SECONDS)
                # Deliveries already in progress count against the two-slot
                # limit from the instant guard engages (possibly more than
                # two).  A paused client never sends, so its connection stays
                # non-readable and keeps the slot until it disconnects or
                # issues its next request after consuming the response.
                for state in self.streaming:
                    state.holds_cutout_slot = True
                    self.deliveries += 1
                    affected.append(state)
            else:
                # Normal mode cancels every still-pending guard deadline;
                # requests that already ended are not revived.  The two-slot
                # limit disappears, and existing deliveries simply stop being
                # counted while they finish on their own.
                for state in self.awaiting:
                    state.cancel_cutout()
                for state in self.streaming:
                    if state.holds_cutout_slot:
                        state.holds_cutout_slot = False
                        affected.append(state)
                self.deliveries = 0
        if self.on_mode_change is not None:
            self.on_mode_change(want_guard, affected)
        return True

    def register_cutout(self, state):
        with self.lock:
            self.awaiting.add(state)
            if self.guard:
                state.arm_cutout(time.monotonic() + INTAKE_GUARD_SECONDS)

    def unregister_cutout(self, state):
        with self.lock:
            self.awaiting.discard(state)

    def register_streaming(self, state):
        """Track a cutout whose response is draining.

        In guard mode the handler already reserved the slot via admit_cutout,
        so this only records the state.  In normal mode no slot exists yet; a
        later switch to guard reserves one through set_mode.
        """
        with self.lock:
            self.streaming.add(state)
            return state.holds_cutout_slot

    def unregister_streaming(self, state):
        with self.lock:
            self.streaming.discard(state)

    def admit_cutout(self):
        """Reserve a guard delivery slot.

        Normal mode has no limit and always admits.  In guard mode a False
        result means the two delivery slots are full (HTTP 503).
        """
        with self.lock:
            if not self.guard:
                return True
            if self.deliveries >= INTAKE_CUTOUT_SLOTS:
                return False
            self.deliveries += 1
            return True

    def release_cutout(self):
        with self.lock:
            if self.deliveries > 0:
                self.deliveries -= 1

    def reset_for_shutdown(self):
        with self.lock:
            for state in list(self.awaiting):
                state.cancel_cutout()


class _IntakeRawReader(io.RawIOBase):
    """Raw IO feeding intake-buffered bytes first, then the real socket."""

    def __init__(self, sock):
        self._sock = sock

    def readable(self):
        return True

    def writable(self):
        return False

    def readinto(self, buffer):
        prefix = self._sock._buf
        if prefix:
            take = min(len(buffer), len(prefix))
            buffer[:take] = prefix[:take]
            self._sock._buf = prefix[take:]
            return take
        return self._sock._sock.recv_into(buffer, len(buffer))


class _IntakeWriteFile:
    """Unbuffered write side so every response byte reaches the socket."""

    def __init__(self, sock):
        self._sock = sock

    def write(self, data):
        self._sock.sendall(bytes(data))
        return len(data)

    def flush(self):
        pass

    def close(self):
        pass

    def writable(self):
        return True

    def fileno(self):
        return self._sock.fileno()


class PreloadedSocket:
    """Raw socket wrapper presenting bytes the intake thread already read.

    The selector thread fully buffers request bodies before handing a
    connection to a worker.  ``http.server`` builds buffered file objects over
    the raw socket, so the read side serves those preloaded bytes first and
    then transparently falls through to the real socket.
    """

    def __init__(self, sock, preloaded):
        self._sock = sock
        self._buf = bytearray(preloaded)
        self._reader = None
        # Delivery flags read back by the intake worker after the handler runs.
        self._is_cutout_delivery = False
        self._holds_cutout_slot = False
        self._done_close = False

    def makefile(self, mode='r', buffering=None, *, encoding=None,
                 errors=None, newline=None):
        if 'r' in mode:
            # BufferedReader keeps any over-read internally; its contents are
            # recovered in Handler.finish() as the next request's prefix.
            self._reader = io.BufferedReader(_IntakeRawReader(self))
            return self._reader
        return _IntakeWriteFile(self)

    def settimeout(self, value):
        return self._sock.settimeout(value)

    def gettimeout(self):
        return self._sock.gettimeout()

    def setblocking(self, flag):
        return self._sock.setblocking(flag)

    def getsockname(self):
        return self._sock.getsockname()

    def getpeername(self):
        return self._sock.getpeername()

    def fileno(self):
        return self._sock.fileno()

    def shutdown(self, how):
        return self._sock.shutdown(how)

    def close(self):
        if self._reader is not None:
            try:
                self._reader.detach()
            except (OSError, ValueError):
                pass
        return self._sock.close()

    def sendall(self, data):
        return self._sock.sendall(data)

    def send(self, data, flags=0):
        return self._sock.send(data, flags)

    @property
    def family(self):
        return self._sock.family

    @property
    def type(self):
        return self._sock.type

    @property
    def proto(self):
        return self._sock.proto

    def __getattr__(self, name):
        return getattr(self._sock, name)


class _ConnectionState:
    """Selector-side bookkeeping for one accepted client socket."""

    def __init__(self, sock, client_address=None):
        self.sock = sock
        self.client_address = client_address
        self.inbound = bytearray()
        self.headers = None
        self.body_needed = 0
        self.body_start = 0
        self.cutout = False
        self.deadline = None  # absolute monotonic guard deadline, or None
        self.idle_since = time.monotonic()
        self.closed = False
        self.holds_cutout_slot = False
        # True while a cutout success response is draining on this socket;
        # the controller keeps these states to count them on a guard switch.
        self.is_cutout_stream = False

    def arm_cutout(self, deadline):
        self.deadline = deadline

    def cancel_cutout(self):
        self.deadline = None


_REQUEST_LINE = re.compile(rb'^([!-~]+) ([!-~]+) HTTP/1\.1$')


def _parse_headers(blob):
    """Parse a complete HTTP/1.1 head block.

    Returns ``(method, target, headers, head_length, framing)`` where framing
    is ``('length', n)``, ``('chunked',)``, ``('empty',)`` or ``('invalid',)``.
    """
    head, _, _rest = blob.partition(b'\r\n\r\n')
    lines = head.split(b'\r\n')
    match = _REQUEST_LINE.fullmatch(lines[0])
    if match is None:
        return None
    method, target = match.group(1).decode('latin-1'), match.group(2).decode('latin-1')
    headers = []
    seen = set()
    for line in lines[1:]:
        name, sep, value = line.partition(b':')
        if not sep or not name or name[:1].isspace() or name[-1:].isspace():
            return None
        try:
            key = name.decode('latin-1')
            val = value.strip(b' \t').decode('latin-1')
        except UnicodeDecodeError:
            return None
        lname = key.lower()
        if lname in seen:
            return None
        seen.add(lname)
        headers.append((lname, val))
    header_map = {key: value for key, value in headers}
    if 'transfer-encoding' in header_map:
        framing = ('chunked',)
    else:
        declared = header_map.get('content-length')
        if declared is None:
            framing = ('empty',)
        elif not re.fullmatch(r'[0-9]+', declared):
            framing = ('invalid',)
        else:
            framing = ('length', int(declared))
    return method, target, header_map, len(head) + 4, framing


class IntakeManager:
    """One selector thread that fronts every client connection.

    Slow request bodies are collected here instead of pinning a worker thread:
    a paused /cutout sender only costs its socket's selector registration.
    Complete requests are dispatched to a bounded worker pool, and keep-alive
    sockets return here after each response.
    """

    def __init__(self, server):
        self.server = server
        self.control = server.intake_control
        self.selector = selectors.DefaultSelector()
        self.states = {}
        self.jobs = queue.Queue()
        self.wake_r, self.wake_w = socket_module.socketpair()
        self.wake_r.setblocking(False)
        self.wake_w.setblocking(False)
        self.selector.register(self.wake_r, selectors.EVENT_READ, None)
        self._workers = []
        for _ in range(INTAKE_WORKERS):
            thread = Thread(target=self._worker_loop, daemon=True)
            thread.start()
            self._workers.append(thread)
        self.thread = Thread(target=self._run, daemon=True)
        self.stopping = False
        self.control.on_mode_change = self._mode_changed

    def _mode_changed(self, guard, affected):
        # The selector always watches readability, which is all the slot
        # lifetime needs; nothing to re-register.  Wake the loop so freshly
        # armed guard deadlines take effect promptly.
        self.wake()

    def start(self):
        self.thread.start()

    # ------------------------------------------------------------ lifecycle
    def wake(self):
        try:
            self.wake_w.send(b'\x00')
        except (BlockingIOError, OSError):
            pass

    def register(self, sock, client_address):
        sock.setblocking(False)
        state = _ConnectionState(sock, client_address)
        self.states[sock.fileno()] = state
        self.selector.register(sock, selectors.EVENT_READ, state)
        self.wake()

    def close_state(self, state):
        if state.closed:
            return
        state.closed = True
        if state.cutout:
            self.control.unregister_cutout(state)
        if state.is_cutout_stream:
            self.control.unregister_streaming(state)
        if state.holds_cutout_slot:
            # The connection is gone (or being replaced); its delivery ends.
            self.control.release_cutout()
            state.holds_cutout_slot = False
        try:
            self.selector.unregister(state.sock)
        except (KeyError, OSError):
            pass
        try:
            state.sock.close()
        except OSError:
            pass
        self.states.pop(state.sock.fileno(), None)

    def shutdown(self):
        self.stopping = True
        self.control.reset_for_shutdown()
        self.wake()
        for state in list(self.states.values()):
            self.close_state(state)
        # One sentinel per worker, after no more jobs can be enqueued.
        for _ in self._workers:
            self.jobs.put(None)
        self.wake()
        self.thread.join(timeout=5)
        for thread in self._workers:
            thread.join(timeout=2)
        for sock in (self.wake_r, self.wake_w):
            try:
                sock.close()
            except OSError:
                pass
        try:
            self.selector.close()
        except OSError:
            pass

    # --------------------------------------------------------- selector loop
    def _run(self):
        while not self.stopping:
            timeout = min(self._next_timeout(), 0.2)
            try:
                events = self.selector.select(timeout)
            except OSError:
                break
            now = time.monotonic()
            for key, mask in events:
                if key.data is None:
                    self._drain_wake()
                    continue
                self._readable(key.data, now)
            if not events:
                self._sweep(now)

    def _next_timeout(self):
        soonest = time.monotonic() + INTAKE_IDLE_SECONDS
        for state in self.states.values():
            if state.deadline is not None:
                soonest = min(soonest, state.deadline)
            else:
                soonest = min(soonest, state.idle_since + INTAKE_IDLE_SECONDS)
        return max(0.01, soonest - time.monotonic())

    def _sweep(self, now):
        for state in list(self.states.values()):
            if state.deadline is not None and now >= state.deadline:
                self._reply_408_and_close(state)
            elif (not state.is_cutout_stream
                    and now - state.idle_since >= INTAKE_IDLE_SECONDS):
                # A cutout whose response is being downloaded is exempt from
                # the idle limit so a deliberately paused reader keeps its
                # delivery and its slot for as long as the connection survives.
                self.close_state(state)

    def _drain_wake(self):
        try:
            while self.wake_r.recv(4096):
                pass
        except (BlockingIOError, OSError):
            pass

    def _readable(self, state, now):
        try:
            chunk = state.sock.recv(INTAKE_READ_CHUNK)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            self.close_state(state)
            return
        state.idle_since = now
        if not chunk:
            # The peer half-closed its write side.  A request whose headers
            # (and partial body) already arrived is dispatched so the handler
            # returns its ordinary truncation rejection; an idle socket closes.
            if state.headers is not None and state.framing[0] == 'length' \
                    and len(state.inbound) - state.body_start < state.body_needed:
                self._dispatch(state, buffered=bytes(state.inbound))
                return
            self.close_state(state)
            return
        # Inbound data while a cutout delivery slot is held and no next
        # request is being uploaded yet means the client finished consuming
        # that response and is reusing the connection: the delivery has ended
        # and its slot returns to the pool.  A paused reader never sends, so a
        # paused download keeps holding its slot.
        if state.holds_cutout_slot and state.headers is None:
            state.holds_cutout_slot = False
            state.is_cutout_stream = False
            self.control.unregister_streaming(state)
            self.control.release_cutout()
        state.inbound.extend(chunk)
        self._advance(state)

    def _advance(self, state):
        if state.headers is None:
            if b'\r\n\r\n' not in state.inbound:
                if len(state.inbound) > 64 * 1024:
                    self.close_state(state)
                return
            parsed = _parse_headers(bytes(state.inbound))
            if parsed is None:
                self.close_state(state)
                return
            method, target, header_map, head_len, framing = parsed
            state.headers = (method, target, header_map)
            state.head_len = head_len
            state.framing = framing
            state.body_start = head_len
            if framing[0] == 'invalid':
                self.close_state(state)
                return
            if framing[0] == 'chunked':
                # Chunked bodies cannot be framed cheaply; let a worker apply
                # the existing protocol rejection (422) and close handling.
                self._dispatch(state, buffered=bytes(state.inbound))
                return
            length = framing[1] if framing[0] == 'length' else 0
            state.body_needed = length
            if self._is_guarded_cutout(method, target, header_map, length):
                state.cutout = True
                self.control.register_cutout(state)
        if state.framing[0] == 'empty':
            self._dispatch(state, buffered=bytes(state.inbound))
            return
        length = state.body_needed
        # Every protocol body is bounded (cutout 32 KiB, patch 256 KiB), so a
        # complete length-delimited body is buffered here before dispatch; a
        # partial body simply waits for more selector reads or its deadline.
        if len(state.inbound) - state.body_start < length:
            return
        self._dispatch(state, buffered=bytes(state.inbound))

    @staticmethod
    def _is_guarded_cutout(method, target, header_map, length):
        if method != 'POST':
            return False
        split = urlsplit(target)
        if split.path != '/cutout' or split.query:
            return False
        return 1 <= length <= CUTOUT_MAX_BODY

    def _reply_408_and_close(self, state):
        body = b'request body intake deadline exceeded'
        head = (
            b'HTTP/1.1 408 Request Timeout\r\n'
            b'Content-Length: %d\r\n'
            b'Content-Type: text/plain\r\n'
            b'Connection: close\r\n\r\n' % len(body))
        try:
            state.sock.sendall(head + body)
        except OSError:
            pass
        self.close_state(state)

    def _dispatch(self, state, buffered):
        state.headers = None
        state.inbound = bytearray()
        state.deadline = None
        if state.cutout:
            self.control.unregister_cutout(state)
            state.cutout = False
        try:
            self.selector.unregister(state.sock)
        except (KeyError, OSError):
            pass
        self.states.pop(state.sock.fileno(), None)
        state.sock.setblocking(True)
        self.jobs.put((state.sock, state.client_address, buffered))

    # ------------------------------------------------------------ workers
    def _worker_loop(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            sock, client_address, buffered = job
            close = False
            prefix = b''
            is_cutout = False
            holds_slot = False
            try:
                close, prefix, is_cutout, holds_slot = self._serve_one(
                    sock, client_address, buffered)
            except Exception:
                close = True
            if close or self.stopping:
                if holds_slot:
                    self.control.release_cutout()
                try:
                    sock.close()
                except OSError:
                    pass
                continue
            state = _ConnectionState(sock, client_address)
            state.inbound = bytearray(prefix)
            if is_cutout:
                # Track the draining response so a switch to guard can count
                # it, and keep its slot while guard is already engaged.  The
                # slot lives until the client sends again (proving it consumed
                # the response and is reusing the connection) or disconnects;
                # a paused reader never sends, so the slot stays held.
                state.is_cutout_stream = True
                state.holds_cutout_slot = holds_slot
                self.control.register_streaming(state)
            self.states[sock.fileno()] = state
            try:
                sock.setblocking(False)
                self.selector.register(sock, selectors.EVENT_READ, state)
                self.wake()
                # A completed next request may already sit in the prefix;
                # _advance dispatches and removes the state in that case.
                if state.inbound and not state.closed:
                    self._advance(state)
            except (KeyError, OSError):
                self.close_state(state)

    def _serve_one(self, sock, client_address, buffered):
        wrapped = PreloadedSocket(sock, buffered)
        handler = self.server.RequestHandlerClass
        # One handler instance services exactly one request; the keep-alive
        # socket then returns to the selector for the next one.
        handler(wrapped, client_address, self.server)
        is_cutout = getattr(wrapped, '_is_cutout_delivery', False)
        holds_slot = getattr(wrapped, '_holds_cutout_slot', False)
        return (getattr(wrapped, '_done_close', True),
                bytes(wrapped._buf), is_cutout, holds_slot)

class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def setup(self):
        # Let the base class build its buffered file objects with the default
        # timeout first.
        super().setup()
        # The intake selector owns read deadlines and a streaming cutout must
        # survive a paused response reader, so worker sockets block without a
        # short socket timeout once their single request is being serviced.
        if isinstance(self.request, PreloadedSocket):
            self.request.settimeout(None)
            self.connection.settimeout(None)

    def handle(self):
        """Service one framed request, then hand the socket back to intake."""
        self.raw_requestline = self.rfile.readline(65537)
        if len(self.raw_requestline) > 65536:
            self.requestline = ''
            self.request_version = ''
            self.command = ''
            self.send_error(414)
            self.close_connection = True
            return
        if not self.raw_requestline:
            self.close_connection = True
            return
        if not self.parse_request():
            return
        mname = 'do_' + self.command
        if not hasattr(self, mname):
            self.send_error(501, "Unsupported method (%r)" % self.command)
            return
        method = getattr(self, mname)
        method()

    def finish(self):
        # Recover bytes already held in the reader's in-memory buffer without
        # performing a blocking socket read, so the intake layer sees a clean
        # request boundary and a keep-alive socket never stalls here.
        leftover = b''
        if isinstance(self.rfile, io.BufferedReader):
            try:
                # Temporarily make the underlying socket non-blocking: a
                # buffered reader returns its held bytes immediately, and when
                # nothing is buffered the raw read simply raises instead of
                # waiting for the next request.
                self.connection.setblocking(False)
                buffered = self.rfile.peek(1)
                if buffered:
                    leftover = bytes(buffered)
            except (OSError, BlockingIOError):
                leftover = b''
            finally:
                try:
                    self.connection.setblocking(True)
                except OSError:
                    self.close_connection = True
        try:
            super().finish()
        except OSError:
            self.close_connection = True
        wrapped = self.connection
        if isinstance(wrapped, PreloadedSocket):
            # Unconsumed preloaded bytes plus any over-read become the next
            # request's prefix; the flag tells the worker whether to keep the
            # underlying socket open for another request.
            wrapped._buf = bytearray(bytes(wrapped._buf) + leftover)
            wrapped._done_close = self.close_connection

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
        if path == '/sync':
            self.handle_sync(endpoint.query)
            return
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

    # --------------------------------------------------------------- sync journal
    def handle_sync(self, query):
        journal = getattr(self.server, 'journal', None)
        if journal is None:
            self.text(404, 'sync support is disabled')
            return
        try:
            parsed = parse_qs(query, keep_blank_values=True)
        except ValueError as exc:
            self.text(422, str(exc))
            return
        if set(parsed) != {'from'} or any(len(value) != 1
                                          for value in parsed.values()):
            self.text(422, 'sync requires exactly one from view')
            return
        try:
            requested = checked_view(parsed['from'][0])
        except PackageError as exc:
            self.text(422, str(exc))
            return
        try:
            kind, payload, current_view = journal.sync(requested)
        except PackageError as exc:
            self.log_error('sync journal failure: %r', exc)
            self.text(500, 'sync journal failure')
            return
        if kind == 'current':
            # The cursor already points at the live view: nothing to deliver.
            self.send(204, b'', 'application/json',
                      {'X-Tile-View': current_view})
            return
        if kind == 'gone':
            # Expired (rotated out) or never-issued identifier; the client
            # restarts from the current view named in the header.
            self.text(410, 'sync cursor expired or unknown',
                      {'X-Tile-View': current_view})
            return
        body = json.dumps(payload, separators=(',', ':'),
                          sort_keys=False).encode('utf-8')
        try:
            # The complete transition payload is already materialized in
            # ``body``; a paused reader blocks here with the whole promise
            # retained in this frame, independent of later journal rotation.
            self.send(200, body, 'application/json',
                      {'X-Tile-View': payload['to']})
        except OSError:
            # The client disconnected or stopped reading; the stateless cursor
            # can retry the same transition unchanged.
            self.close_connection = True

    def do_POST(self):
        endpoint = urlsplit(self.path)
        path = unquote(endpoint.path)
        if path == '/intake':
            self.handle_intake(endpoint.query)
            return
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

    # -------------------------------------------------------------- intake
    def handle_intake(self, query):
        if not getattr(self.server, 'intake_enabled', False):
            self.text(404, 'intake control is disabled')
            return
        # The control request is bodyless, like activation.
        if self.headers.get('Transfer-Encoding') \
                or self.headers.get('Content-Length', '0') != '0':
            self.close_connection = True
            self.text(422, '/intake does not accept a body')
            return
        try:
            parsed = parse_qs(query, keep_blank_values=True,
                             max_num_fields=1, strict_parsing=True)
            if set(parsed) != {'mode'} or len(parsed['mode']) != 1:
                raise PackageError('intake requires exactly one mode')
            mode = parsed['mode'][0]
            if mode not in ('guard', 'normal'):
                raise PackageError('mode must be guard or normal')
        except (OSError, ValueError) as exc:
            self.text(422, str(exc))
            return
        self.server.intake_control.set_mode(mode)
        self.send(204, b'', 'text/plain')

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

            # Guard mode admits at most two cutout deliveries at once.  A
            # rejected request takes no slot; an admitted one is tracked by the
            # intake layer until the client consumes it or the connection
            # breaks, so a paused download keeps its place.
            control = getattr(self.server, 'intake_control', None)
            if control is not None and not control.admit_cutout():
                self.text(503, 'cutout capacity is saturated')
                return
            wrapped = self.connection
            if isinstance(wrapped, PreloadedSocket):
                wrapped._is_cutout_delivery = True
                # Guard engaged now: the slot is reserved immediately.  When in
                # normal mode the worker registers the streaming connection so
                # a later switch to guard can still count it.
                wrapped._holds_cutout_slot = bool(
                    control is not None and control.guard)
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


class IntakeHTTPServer(HTTPServer):
    """HTTP server whose connections are fronted by one intake thread.

    Accepted sockets are handed to the selector-based IntakeManager instead of
    spawning a thread per connection, so slow request bodies cannot grow the
    process's thread count.  A bounded worker pool services framed requests.
    """

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler_cls, intake_control):
        super().__init__(address, handler_cls)
        self.intake_control = intake_control
        self.intake = IntakeManager(self)
        self.intake.start()

    def process_request(self, request, client_address):
        # The intake thread takes ownership of the socket; no worker thread is
        # consumed until a complete request has been framed.
        self.intake.register(request, client_address)

    def server_close(self):
        try:
            intake = getattr(self, 'intake', None)
            if intake is not None:
                intake.shutdown()
        finally:
            super().server_close()


def server(root, version, port=0, before_tile=None, before_read=None,
           patch_dir=None, archive_dir=None, before_seal=None,
           required_tiles=None, intake_control=False, journal_dir=None):
    if root is not None and not isinstance(root, Path):
        root = Path(root)
    journal = None
    archive = None
    if journal_dir is not None and version is not None:
        # The sync journal is opt-in and fully persistent.  An empty directory
        # bootstraps from root/version; a committed journal recovers the map
        # and transition history from the journal alone (the source pack may
        # already have been moved or deleted).
        journal = SyncJournal(journal_dir)
        if journal.fresh:
            origin = Origin(root, version, before_read=before_read)
            journal.bootstrap(origin.active)
        else:
            current_view, previous_view = journal.recover_views()
            origin = Origin(root, version, before_read=before_read,
                            initial_pack=current_view.pack,
                            initial_view_id=current_view.ident)
            for ident in journal.known_view_idents():
                origin.used_views.add(ident)
            if previous_view is not None:
                # The pack immediately before the newest retained transition
                # is restored as the rollback entry after a restart.
                origin.previous = previous_view
                origin.rollback_available = True
        origin.journal = journal
        if archive_dir is not None:
            archive = ArchiveStore(archive_dir, before_seal=before_seal)
    elif version is None:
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
        if archive_dir is not None:
            archive = ArchiveStore(archive_dir, before_seal=before_seal)
    control = IntakeControl()
    http = IntakeHTTPServer(('127.0.0.1', port), Handler, control)
    # The /intake route exists only when the operator explicitly enables it;
    # the selector/worker front-end always protects against thread growth.
    http.intake_enabled = intake_control
    http.origin = origin
    http.before_tile = before_tile or (lambda *_: None)
    http.patch = PatchStore(patch_dir, origin) if patch_dir is not None else None
    http.archive = archive
    http.journal = journal
    return http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('version', nargs='?', default=None)
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--patch-dir', type=Path, default=None,
                        help='directory holding persistent revision state')
    parser.add_argument('--journal-dir', type=Path, default=None,
                        help='directory holding the persistent /sync transition journal')
    parser.add_argument('--archive-dir', type=Path, default=None,
                        help='directory holding sealed view archives')
    parser.add_argument('--intake-control', action='store_true',
                        help='enable the POST /intake guard/normal control')
    parser.add_argument('--required-tiles', default=None,
                        help='comma-separated x/y coordinates for recovery '
                             'takeover (implies version None)')
    args = parser.parse_args()
    if args.required_tiles is not None:
        required = [item for item in args.required_tiles.split(',') if item]
        http = server(args.root, None, args.port,
                      archive_dir=args.archive_dir, required_tiles=required,
                      intake_control=args.intake_control)
    else:
        if not args.version:
            parser.error('INITIAL_VERSION is required unless '
                         '--required-tiles is given')
        http = server(args.root, args.version, args.port,
                      patch_dir=args.patch_dir, journal_dir=args.journal_dir,
                      archive_dir=args.archive_dir,
                      intake_control=args.intake_control)
    with http:
        print(f'Listening at 127.0.0.1:{http.server_port}', flush=True)
        http.serve_forever()


if __name__ == '__main__':
    main()
