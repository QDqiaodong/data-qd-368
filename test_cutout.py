"""Tests for POST /cutout rectangular PGM cutouts with fallback tiles."""
import hashlib
import json
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import tracemalloc
import unittest

from scenario import write_pack
from tile_origin import parse_pgm_pixels, server, validate_cutout_request


def pgm(side, pixels):
    return b'P5\n%d %d\n255\n' % (side, side) + bytes(pixels)


def pgm_with_comment(side, pixels):
    return b'P5\n# map cartography 3\n%d %d\n# second comment line\n255\n' % (
        side, side) + bytes(pixels)


def pgm_pixels(tile, side):
    """Strip a valid PGM header, returning the raw pixel bytes."""
    view = parse_pgm_pixels(tile, side)
    return bytes(view)


def make_conn(port, timeout=8):
    return HTTPConnection('127.0.0.1', port, timeout=timeout)


def cutout(conn, payload):
    body = json.dumps(payload).encode()
    conn.request('POST', '/cutout', body=body,
                 headers={'Content-Type': 'application/json'})
    response = conn.getresponse()
    return response, response.read()


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


class PgmParsingTests(unittest.TestCase):
    def test_accepts_comments_whitespace_and_special_pixel_bytes(self):
        tile = pgm_with_comment(3, [0x23, 0x0A, 0, 255, 1, 2, 3, 4, 5])
        pixels = parse_pgm_pixels(tile, 3)
        self.assertIsNotNone(pixels)
        self.assertEqual(pixels[0], 0x23)
        self.assertEqual(pixels[1], 0x0A)
        self.assertEqual(len(pixels), 9)
        # Whitespace variants between header fields are allowed.
        spaced = b'P5  \t 3  3  255\n' + bytes(9)
        self.assertIsNotNone(parse_pgm_pixels(spaced, 3))

    def test_rejects_truncated_and_malformed_tiles(self):
        good = pgm(2, [1, 2, 3, 4])
        self.assertIsNotNone(parse_pgm_pixels(good, 2))
        # Digest-valid but missing its last pixel.
        self.assertIsNone(parse_pgm_pixels(good[:-1], 2))
        self.assertIsNone(parse_pgm_pixels(b'P5\n2 2\n254\n' + bytes(4), 2))
        self.assertIsNone(parse_pgm_pixels(b'P5\n3 2\n255\n' + bytes(6), 2))
        self.assertIsNone(parse_pgm_pixels(b'P5\n2 2\n255\r\n' + bytes(4), 2))
        self.assertIsNone(parse_pgm_pixels(b'P5\n2 2\n255\n' + bytes(5), 2))
        self.assertIsNone(parse_pgm_pixels(b'P6\n2 2\n255\n' + bytes(4), 2))
        self.assertIsNone(parse_pgm_pixels(b'P5x\n2 2\n255\n' + bytes(4), 2))
        # A comment with no terminating newline cannot end the header.
        self.assertIsNone(parse_pgm_pixels(b'P5\n# unterminated', 2))

    def test_validation_logic_without_a_server(self):
        valid = {'side': 4, 'cells': [[['0/0']]], 'box': [0, 0, 2, 2]}
        self.assertEqual(validate_cutout_request(valid),
                         (4, [[['0/0']]], (0, 0, 2, 2)))
        bad_requests = [
            {}, {'side': 4, 'cells': [['0/0']], 'box': [0, 0, 2, 2]},
            {'side': 0, 'cells': [[['0/0']]], 'box': [0, 0, 1, 1]},
            {'side': 257, 'cells': [[['0/0']]], 'box': [0, 0, 1, 1]},
            {'side': True, 'cells': [[['0/0']]], 'box': [0, 0, 1, 1]},
            {'side': 4, 'cells': [], 'box': [0, 0, 1, 1]},
            {'side': 4, 'cells': [[]], 'box': [0, 0, 1, 1]},
            {'side': 4, 'cells': [[['0/0']], [['1/1'], ['2/2']]],
             'box': [0, 0, 1, 1]},
            {'side': 4, 'cells': [[['0/0', '1/1', '2/2']]], 'box': [0, 0, 1, 1]},
            {'side': 4, 'cells': [[['bad!']]], 'box': [0, 0, 1, 1]},
            {'side': 4, 'cells': [[[1]]], 'box': [0, 0, 1, 1]},
            {'side': 4, 'cells': [[['0/0']] * 257], 'box': [0, 0, 1, 1]},
            {'side': 4, 'cells': [['0/0']], 'box': [0, 0]},
            {'side': 4, 'cells': [['0/0']], 'box': [0, 0, 0, 1]},
            {'side': 4, 'cells': [['0/0']], 'box': [-1, 0, 1, 1]},
            {'side': 4, 'cells': [['0/0']], 'box': [0, 0, 5, 1]},
            {'side': 4, 'cells': [['0/0']], 'box': [0, 0, 1, 5]},
            {'side': 4, 'cells': [['0/0']], 'box': [0, 0, 4, 4 * 8 * 1024 * 1024 // 4 + 1]},
        ]
        for bad in bad_requests:
            with self.assertRaises(Exception, msg=bad):
                validate_cutout_request(bad)


class CutoutTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._http = None
        self._thread = None

    def tearDown(self):
        if self._http is not None:
            self._http.shutdown()
            if self._thread is not None:
                self._thread.join(timeout=5)
            self._http.server_close()
        self._tmp.cleanup()

    def start(self, initial='v1', before_tile=None):
        self._http = server(self.root, initial, before_tile=before_tile)
        self._thread = Thread(target=self._http.serve_forever,
                              kwargs={'poll_interval': 0.02}, daemon=True)
        self._thread.start()
        return self._http.server_port

    def cutout(self, conn, payload):
        response, body = cutout(conn, payload)
        return (response.status,
                {k: v for k, v in response.getheaders()}, body)


class CutoutFunctionalTests(CutoutTestBase):
    def build_grid(self, side=4):
        self.side = side
        # Cell (0, 0): healthy preferred tile.
        self.healthy = pgm(side, [(r * side + c) % 256
                                  for r in range(side) for c in range(side)])
        # Cell (1, 0): preferred is digest-valid but missing its last pixel.
        self.truncated_full = pgm(side, [100] * side * side)
        self.truncated = self.truncated_full[:-1]
        # Backup begins pixel region with 0x23 and includes 0x0A.
        backup_pixels = [0x23, 0x0A] + [7] * (side * side - 2)
        self.backup = pgm_with_comment(side, backup_pixels)
        # Cell (0, 1): preferred missing from the pack entirely; backup present.
        self.cell01 = pgm(side, [50] * side * side)
        # Cell (1, 1): no usable tile at all.
        self.coord00, self.coord10 = '0/0', '1/0'
        self.coord01, self.coord11 = '2/0', '3/0'
        self.backup10 = '4/0'
        self.backup11 = '5/0'
        tiles = {
            self.coord00: self.healthy,
            self.coord10: self.truncated,
            self.backup10: self.backup,
            self.coord01: self.cell01,
        }
        write_pack(self.root, 'v1', tiles)
        # A second generation swaps in a replacement tile.
        self.v2_healthy = pgm(side, [200] * side * side)
        write_pack(self.root, 'v2', {**tiles, self.coord00: self.v2_healthy})

    def cells(self):
        return [
            [[self.coord00], [self.coord10, self.backup10]],
            [[self.coord01], [self.coord11, self.backup11]],
        ]

    def test_intersecting_unusable_cell_returns_422_but_avoiding_it_succeeds(self):
        self.build_grid()
        port = self.start()
        conn = make_conn(port)
        side = self.side
        # Rectangle covering the whole 2x2 grid intersects cell (1, 1), which
        # has no usable tile.
        bad = {'side': side, 'cells': self.cells(),
               'box': [0, 0, 2 * side, 2 * side]}
        status, headers, body = self.cutout(conn, bad)
        self.assertEqual(status, 422, body)
        self.assertNotIn('ETag', headers)
        # A rectangle avoiding row 1 succeeds and uses both fallbacks.
        ok = {'side': side, 'cells': self.cells(),
              'box': [0, 0, 2 * side, side]}
        status, headers, body = self.cutout(conn, ok)
        self.assertEqual(status, 200, body)
        self.assertEqual(headers['Content-Type'], 'image/x-portable-graymap')
        # Row 0 of the grid is healthy cell (0,0) then fallback cell (1,0).
        # Each output row spans both side-by-side cells, so the pixels interleave.
        hp = pgm_pixels(self.healthy, side)
        bp = pgm_pixels(self.backup, side)
        expected_pixels = b''.join(
            hp[r * side:(r + 1) * side] + bp[r * side:(r + 1) * side]
            for r in range(side))
        expected = b'P5\n%d %d\n255\n' % (2 * side, side) + expected_pixels
        self.assertEqual(body, expected)
        # The backup's 0x23 / 0x0A pixels survive as ordinary gray values.
        self.assertEqual(body[len(b'P5\n8 4\n255\n') + side:][:2], b'\x23\x0a')
        self.assertEqual(headers['Content-Length'], str(len(body)))
        self.assertEqual(headers['ETag'], '"%s"' % sha256_hex(body))
        self.assertTrue(headers['X-Tile-View'])
        conn.close()

    def test_healthy_preferred_is_kept_and_partial_box_crops_tiles(self):
        self.build_grid()
        port = self.start()
        conn = make_conn(port)
        side = self.side
        # Only cell (0, 0), a partial interior crop [1,1) of size 2x2.
        request = {'side': side, 'cells': self.cells(),
                   'box': [1, 1, 2, 2]}
        status, headers, body = self.cutout(conn, request)
        self.assertEqual(status, 200, body)
        healthy_pixels = pgm_pixels(self.healthy, side)
        expected_pixels = (healthy_pixels[side + 1:side + 3]
                           + healthy_pixels[2 * side + 1:2 * side + 3])
        self.assertEqual(body, b'P5\n2 2\n255\n' + expected_pixels)
        conn.close()

    def test_crop_spanning_tiles_picks_fallback_and_special_bytes(self):
        self.build_grid()
        port = self.start()
        conn = make_conn(port)
        side = self.side
        # Box columns side-2 .. side+1, rows 0..1: crosses from cell (0,0)
        # into cell (1,0), whose truncated preferred falls back to the tile
        # whose first pixel is 0x23 and second is 0x0A.
        request = {'side': side, 'cells': self.cells(),
                   'box': [side - 2, 0, 4, 2]}
        status, headers, body = self.cutout(conn, request)
        self.assertEqual(status, 200, body)
        healthy_pixels = pgm_pixels(self.healthy, side)
        backup_pixels = pgm_pixels(self.backup, side)
        expected = (
            b'P5\n4 2\n255\n'
            + healthy_pixels[side - 2:side] + backup_pixels[0:2]
            + healthy_pixels[2 * side - 2:2 * side] + backup_pixels[side:side + 2]
        )
        self.assertEqual(body, expected)
        self.assertEqual(headers['ETag'], '"%s"' % sha256_hex(body))
        conn.close()

    def test_non_intersecting_cells_still_must_be_well_formed(self):
        self.build_grid()
        port = self.start()
        conn = make_conn(port)
        side = self.side
        base = self.cells()
        good = {'side': side, 'cells': base, 'box': [0, 0, 1, 1]}
        self.assertEqual(self.cutout(conn, good)[0], 200)
        malformed = [row[:] for row in base]
        malformed[1][1] = ['not-a-coordinate']
        bad = {'side': side, 'cells': malformed, 'box': [0, 0, 1, 1]}
        self.assertEqual(self.cutout(conn, bad)[0], 422)
        # Unintersected cells may be empty; only the touched cell needs a tile.
        empty = [[[self.coord00], []], [[], [self.coord11]]]
        ok = {'side': side, 'cells': empty, 'box': [0, 0, 1, 1]}
        self.assertEqual(self.cutout(conn, ok)[0], 200)
        # But an intersecting empty cell (1, 0) has no usable tile.
        self.assertEqual(
            self.cutout(conn, {'side': side, 'cells': empty,
                               'box': [side, 0, side, side]})[0], 422)
        conn.close()

    def test_request_format_rejections(self):
        self.build_grid()
        port = self.start()
        base = {'side': self.side, 'cells': self.cells(),
                'box': [0, 0, 1, 1]}
        for mutation in (
            lambda d: d.update(extra=1),
            lambda d: d.pop('side'),
            lambda d: d.update(side='4'),
            lambda d: d.update(box=[0, 0, 1.5, 1]),
            lambda d: d.update(cells='nope'),
        ):
            conn = make_conn(port)
            copy = dict(base)
            mutation(copy)
            self.assertEqual(self.cutout(conn, copy)[0], 422, copy)
            conn.close()
        conn = make_conn(port)
        conn.request('POST', '/cutout?x=1', body=b'{}',
                     headers={'Content-Length': '2'})
        self.assertEqual(conn.getresponse().status, 422)
        conn.close()
        # Oversized body is refused before JSON parsing.
        conn = make_conn(port)
        huge = json.dumps({'side': 1, 'cells': [[['0/0']]],
                           'box': [0, 0, 1, 1], 'pad': 'z' * 33000}).encode()
        conn.request('POST', '/cutout', body=huge,
                     headers={'Content-Length': str(len(huge))})
        self.assertEqual(conn.getresponse().status, 422)
        conn.close()
        # A non-JSON body is 422 and the connection stays usable.
        conn = make_conn(port)
        status, _, body = self.cutout(conn, 'not json at all')
        self.assertEqual(status, 422)
        status, _, _ = self.cutout(conn, base)
        self.assertEqual(status, 200)
        conn.close()

    def test_additional_boundary_and_digest_behaviors(self):
        self.build_grid()
        port = self.start()
        conn = make_conn(port)
        side = self.side
        # A digest-valid but truncated preferred tile falls back; when the
        # backup is also unusable the intersecting cell yields 422.
        doubly_bad = [[[self.coord10], ['9/9']]]
        status, _, body = self.cutout(
            conn, {'side': side, 'cells': doubly_bad,
                   'box': [0, 0, 1, 1]})
        self.assertEqual(status, 422)
        # 8 MiB pixel boundary: the validator unit test proves the exact
        # boundary arithmetic; over HTTP the request caps prevent reaching it.
        limit_box = [0, 0, side, 8 * 1024 * 1024 // side + 1]
        status, _, _ = self.cutout(
            conn, {'side': side, 'cells': [[[self.coord00]]],
                   'box': limit_box})
        self.assertEqual(status, 422)
        # A box exactly matching the grid bounds is accepted; one pixel past
        # either edge is rejected as outside the grid.
        exact = {'side': side, 'cells': self.cells(),
                 'box': [0, 0, 2 * side, side]}
        self.assertEqual(self.cutout(conn, exact)[0], 200)
        outside = {'side': side, 'cells': self.cells(),
                   'box': [0, 0, 2 * side + 1, 1]}
        self.assertEqual(self.cutout(conn, outside)[0], 422)
        # Content-Length 0 is a malformed body.
        conn.request('POST', '/cutout', body=b'',
                     headers={'Content-Length': '0'})
        self.assertEqual(conn.getresponse().status, 422)
        conn.close()

    def test_wrong_side_tile_is_not_usable_even_with_valid_digest(self):
        # A digest-valid tile whose PGM dimensions differ from the request's
        # side cannot serve the cell.
        side = 4
        wrong = pgm(2, [9, 8, 7, 6])
        write_pack(self.root, 'v1', {'0/0': wrong})
        port = self.start()
        conn = make_conn(port)
        status, _, body = self.cutout(
            conn, {'side': side, 'cells': [[['0/0']]],
                   'box': [0, 0, 1, 1]})
        self.assertEqual(status, 422, body)
        conn.close()

    def test_new_requests_see_the_current_generation(self):
        self.build_grid()
        port = self.start()
        conn = make_conn(port)
        side = self.side
        request = {'side': side, 'cells': self.cells(), 'box': [0, 0, 1, 1]}
        status, headers, body = self.cutout(conn, request)
        self.assertEqual(status, 200)
        first_view = headers['X-Tile-View']
        activated = make_conn(port)
        activated.request('POST', '/activate?version=v2&expected=v1')
        response = activated.getresponse()
        self.assertEqual(response.status, 200)
        response.read()
        activated.close()
        status, headers, body = self.cutout(conn, request)
        self.assertEqual(status, 200)
        self.assertNotEqual(headers['X-Tile-View'], first_view)
        # The new generation's replacement pixel now appears in the cutout.
        self.assertEqual(body, b'P5\n1 1\n255\n' + bytes([200]))
        conn.close()


GRID_COLUMNS = 16
GRID_ROWS = 8
TILE_SIDE = 256
GRID_KEYS = [f'{col}/{row}' for row in range(GRID_ROWS)
             for col in range(GRID_COLUMNS)]
# A valid side-256 P5 tile is 65536 pixels plus a 15-byte header, so a pack
# under the immutable 8 MiB tile-byte cap can hold 120 such tiles.  The cutout
# covers the 15 populated columns (the 16th column stays empty and untouched),
# exporting 120 x 64 KiB of pixels against the 8 MiB rectangle budget.
POPULATED_COLUMNS = 15
POPULATED_KEYS = [f'{col}/{row}' for row in range(GRID_ROWS)
                  for col in range(POPULATED_COLUMNS)]
CUT_WIDTH = POPULATED_COLUMNS * TILE_SIDE   # 3840
CUT_HEIGHT = GRID_ROWS * TILE_SIDE          # 2048
PIXEL_TOTAL = CUT_WIDTH * CUT_HEIGHT        # 120 x 64 KiB, under 8 MiB
PGM_HEADER = b'P5\n3840 2048\n255\n'


def big_tile(version_index, cell_index):
    """One deterministic 64 KiB side-256 PGM tile."""
    block = hashlib.sha256(
        f'v{version_index}:cell{cell_index}'.encode()).digest()
    pixels = bytes((block[i % 32] + cell_index + version_index) % 256
                   for i in range(TILE_SIDE * TILE_SIDE))
    return b'P5\n256 256\n255\n' + pixels


def expected_pixel(version_index, cell_count_columns, linear_index):
    """Expected gray value at output position in a full-grid cutout."""
    out_col = linear_index % (cell_count_columns * TILE_SIDE)
    out_row = linear_index // (cell_count_columns * TILE_SIDE)
    grid_col = out_col // TILE_SIDE
    grid_row = out_row // TILE_SIDE
    cell_index = grid_row * cell_count_columns + grid_col
    offset = (out_row % TILE_SIDE) * TILE_SIDE + (out_col % TILE_SIDE)
    block = hashlib.sha256(
        f'v{version_index}:cell{cell_index}'.encode()).digest()
    return (block[offset % 32] + cell_index + version_index) % 256


def pack_byte_size(root, version):
    return sum(path.stat().st_size
               for path in (root / version).iterdir() if path.is_file())


class CutoutStreamingTests(CutoutTestBase):
    def test_paused_body_survives_two_activations_and_verifies_on_resume(self):
        # Initial pack: 126 populated cells, exactly 8 MiB of exported pixels.
        initial_tiles = {key: big_tile(1, i)
                         for i, key in enumerate(POPULATED_KEYS)}
        write_pack(self.root, 'v1', initial_tiles)
        # Two new packs of at most 256 KiB each, reusing two coordinates.
        v2_tiles = {key: big_tile(2, i) for i, key in enumerate(POPULATED_KEYS[:2])}
        v3_tiles = {key: big_tile(3, i) for i, key in enumerate(POPULATED_KEYS[:2])}
        write_pack(self.root, 'v2', v2_tiles)
        write_pack(self.root, 'v3', v3_tiles)
        self.assertLessEqual(pack_byte_size(self.root, 'v2'), 256 * 1024)
        self.assertLessEqual(pack_byte_size(self.root, 'v3'), 256 * 1024)

        port = self.start(initial='v1')
        generation = make_conn(port)
        generation.request('GET', '/generation')
        gen_response = generation.getresponse()
        self.assertEqual(gen_response.read(), b'v1')
        generation.close()

        cells = [[[f'{col}/{row}'] for col in range(GRID_COLUMNS)]
                 for row in range(GRID_ROWS)]
        request = {'side': TILE_SIDE, 'cells': cells,
                   'box': [0, 0, CUT_WIDTH, CUT_HEIGHT]}

        import socket
        sock = socket.create_connection(('127.0.0.1', port), timeout=15)
        raw_request = json.dumps(request).encode()
        sock.sendall(
            b'POST /cutout HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n'
            b'Content-Length: %d\r\nConnection: close\r\n\r\n' % len(raw_request)
            + raw_request)

        # Read only the response headers, then pause before the body.
        header_blob = b''
        while b'\r\n\r\n' not in header_blob:
            chunk = sock.recv(4096)
            self.assertTrue(chunk, 'server closed before sending headers')
            header_blob += chunk
        head, _, first_body = header_blob.partition(b'\r\n\r\n')
        lines = head.split(b'\r\n')
        self.assertTrue(lines[0].startswith(b'HTTP/1.1 200'), lines[0])
        response_headers = {}
        for line in lines[1:]:
            name, _, value = line.partition(b':')
            response_headers[name.decode().lower()] = value.strip().decode()
        self.assertEqual(response_headers['content-type'],
                         'image/x-portable-graymap')
        declared_length = int(response_headers['content-length'])
        self.assertEqual(declared_length, len(PGM_HEADER) + PIXEL_TOTAL)
        self.assertLessEqual(PIXEL_TOTAL, 8 * 1024 * 1024)
        cutout_view = response_headers['x-tile-view']
        etag = response_headers['etag']
        self.assertEqual(etag[0] + etag[-1], '""')

        # Two legal activations complete while the cutout body is paused.
        activated_views = []
        for target, expected in (('v2', 'v1'), ('v3', 'v2')):
            operator = make_conn(port)
            operator.request(
                'POST', f'/activate?version={target}&expected={expected}')
            response = operator.getresponse()
            self.assertEqual(response.status, 200, response.read())
            activated_views.append(response.getheader('X-Tile-View'))
            response.read()
            operator.close()
        self.assertEqual(len(set(activated_views)), 2)
        self.assertNotIn(cutout_view, activated_views)

        # Resume and verify every byte against the cutout's held view.
        self.assertTrue(first_body.startswith(PGM_HEADER))
        digest = hashlib.sha256()
        digest.update(first_body)
        received = len(first_body)
        pixel_index = 0
        for value in first_body[len(PGM_HEADER):]:
            self.assertEqual(
                value, expected_pixel(1, POPULATED_COLUMNS, pixel_index))
            pixel_index += 1
        while received < declared_length:
            chunk = sock.recv(65536)
            self.assertTrue(chunk, 'body truncated')
            digest.update(chunk)
            received += len(chunk)
            for value in chunk:
                self.assertEqual(
                    value, expected_pixel(1, POPULATED_COLUMNS, pixel_index))
                pixel_index += 1
        sock.close()
        self.assertEqual(received, declared_length)
        self.assertEqual(pixel_index, PIXEL_TOTAL)
        self.assertEqual(etag, '"%s"' % digest.hexdigest())

        # New tile reads reflect the current generation (v3), not the held view.
        reader = make_conn(port)
        reader.request('GET', f'/tile/{POPULATED_KEYS[0]}')
        response = reader.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.read(), v3_tiles[POPULATED_KEYS[0]])
        self.assertEqual(response.getheader('X-Tile-View'),
                         activated_views[1])
        self.assertNotEqual(response.getheader('X-Tile-View'), cutout_view)
        reader.close()


class CutoutMemoryTests(CutoutTestBase):
    def test_peak_python_allocation_under_two_mib(self):
        initial_tiles = {key: big_tile(1, i)
                         for i, key in enumerate(POPULATED_KEYS)}
        write_pack(self.root, 'v1', initial_tiles)
        v2_tiles = {key: big_tile(2, i) for i, key in enumerate(POPULATED_KEYS[:2])}
        v3_tiles = {key: big_tile(3, i) for i, key in enumerate(POPULATED_KEYS[:2])}
        write_pack(self.root, 'v2', v2_tiles)
        write_pack(self.root, 'v3', v3_tiles)
        # The two new packs each stay at or below 256 KiB on disk.
        self.assertLessEqual(pack_byte_size(self.root, 'v2'), 256 * 1024)
        self.assertLessEqual(pack_byte_size(self.root, 'v3'), 256 * 1024)

        port = self.start(initial='v1')
        # Initial pack loading happens before tracing, per the requirement.
        tracemalloc.start()
        try:
            import socket
            cells = [[[f'{col}/{row}'] for col in range(GRID_COLUMNS)]
                     for row in range(GRID_ROWS)]
            request = {'side': TILE_SIDE, 'cells': cells,
                       'box': [0, 0, CUT_WIDTH, CUT_HEIGHT]}
            sock = socket.create_connection(('127.0.0.1', port), timeout=15)
            raw_request = json.dumps(request).encode()
            sock.sendall(
                b'POST /cutout HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n'
                b'Connection: close\r\n\r\n' % len(raw_request) + raw_request)
            header_blob = b''
            while b'\r\n\r\n' not in header_blob:
                header_blob += sock.recv(4096)
            head, _, first_body = header_blob.partition(b'\r\n\r\n')
            self.assertTrue(
                head.split(b'\r\n')[0].startswith(b'HTTP/1.1 200'))
            etag = None
            declared_length = None
            for line in head.split(b'\r\n')[1:]:
                name, _, value = line.partition(b':')
                name = name.decode().lower()
                if name == 'etag':
                    etag = value.strip().decode()
                elif name == 'content-length':
                    declared_length = int(value)

            # Two activations run while the cutout's body remains unread.
            views = []
            for target, expected in (('v2', 'v1'), ('v3', 'v2')):
                operator = make_conn(port)
                operator.request(
                    'POST', f'/activate?version={target}&expected={expected}')
                response = operator.getresponse()
                self.assertEqual(response.status, 200, response.read())
                views.append(response.getheader('X-Tile-View'))
                response.read()
                operator.close()
            self.assertNotEqual(views[0], views[1])

            # Drain the original cutout, hashing incrementally.
            digest = hashlib.sha256()
            digest.update(first_body)
            received = len(first_body)
            while received < declared_length:
                chunk = sock.recv(65536)
                self.assertTrue(chunk)
                digest.update(chunk)
                received += len(chunk)
            sock.close()
            self.assertEqual(received, declared_length)
            self.assertEqual(etag, '"%s"' % digest.hexdigest())

            # A fresh tile read under the current generation still works.
            reader = make_conn(port)
            reader.request('GET', f'/tile/{POPULATED_KEYS[0]}')
            response = reader.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.read(), v3_tiles[POPULATED_KEYS[0]])
            reader.close()

            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 2 * 1024 * 1024, peak)


if __name__ == '__main__':
    unittest.main()
