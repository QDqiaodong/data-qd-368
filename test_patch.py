"""Tests for the persistent revision (patch) protocol."""
import hashlib
import json
import socket
import stat
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest

from scenario import write_pack
import tile_origin
from tile_origin import server


def sha(data):
    return hashlib.sha256(data).hexdigest()


def make_conn(port, timeout=8):
    return HTTPConnection('127.0.0.1', port, timeout=timeout)


def call(conn, method, path, body=None, headers=None):
    conn.request(method, path, body=body, headers=headers or {})
    response = conn.getresponse()
    data = response.read()
    return (response.status, {k: v for k, v in response.getheaders()}, data)


def raw_truncated(port, path, declared, sent):
    sock = socket.create_connection(('127.0.0.1', port), timeout=5)
    try:
        sock.sendall(
            f'PUT {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {declared}\r\n\r\n'
            .encode() + sent)
        sock.shutdown(socket.SHUT_WR)
        sock.settimeout(5)
        try:
            line = sock.recv(64).split(b'\r\n')[0].decode()
        except OSError:
            line = ''
    finally:
        sock.close()
    return line


def allocated_bytes(patch_dir):
    total = 0
    for path in Path(patch_dir).rglob('*'):
        try:
            st = path.stat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode):
            total += st.st_blocks * 512
    return total


class PatchTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / 'root'
        self.patch_dir = self.tmp / 'patch'
        self.root.mkdir()
        self._http = None
        self._thread = None

    def tearDown(self):
        if self._http is not None:
            self._http.shutdown()
            if self._thread is not None:
                self._thread.join(timeout=5)
            self._http.server_close()
        self._tmp.cleanup()

    def start(self, root_version='v1', patch_dir=None, before_tile=None):
        self._http = server(self.root, root_version,
                            patch_dir=self.patch_dir if patch_dir is None else patch_dir,
                            before_tile=before_tile)
        self._thread = Thread(target=self._http.serve_forever,
                              kwargs={'poll_interval': 0.02}, daemon=True)
        self._thread.start()
        return self._http.server_port

    def write_packs(self):
        self.old_a = b'P5\n2 1\n255\n\x01\x02'
        self.old_b = b'P5\n2 1\n255\n\x03\x04'
        self.u_old = b'P5\n2 1\n255\n\x77\x88'
        self.v2_a = b'P5\n2 1\n255\n\xaa\x01'
        self.v2_u = b'P5\n2 1\n255\n\xbb\x02'
        self.v3_u = b'P5\n2 1\n255\n\xcc\x03'
        write_pack(self.root, 'v1', {'3/5': self.old_a, '4/5': self.old_b,
                                     '9/9': self.u_old})
        write_pack(self.root, 'v2', {'3/5': self.v2_a, '4/5': self.old_b,
                                     '9/9': self.v2_u})
        write_pack(self.root, 'v3', {'3/5': self.old_a, '4/5': self.old_b,
                                     '9/9': self.v3_u})

    def view(self, conn):
        status, headers, body = call(conn, 'GET', '/generation')
        self.assertEqual(status, 200)
        return headers['X-Tile-View']

    def manifest(self, entries):
        return {key: {'old': sha(old), 'new': sha(new), 'size': len(new)}
                for key, (old, new) in entries.items()}

    def create_patch(self, conn, pid, view, manifest, expected=201):
        status, headers, body = call(
            conn, 'PUT', f'/patch/{pid}?base={view}',
            json.dumps(manifest).encode(), {'Content-Type': 'application/json'})
        self.assertEqual(status, expected, body)
        return status, headers, body

    def put_segment(self, conn, pid, key, at, data, expected=204):
        status, _, body = call(conn, 'PUT', f'/patch/{pid}/{key}?at={at}', data)
        self.assertEqual(status, expected, body)
        return status, body


class CreationTests(PatchTestBase):
    def test_patch_routes_absent_without_patch_dir(self):
        # server(..., patch_dir=None) explicitly disables the feature.
        write_pack(self.root, 'v1', {'3/5': b'P5\n2 1\n255\n\x01\x02'})
        http = server(self.root, 'v1')
        thread = Thread(target=http.serve_forever, kwargs={'poll_interval': 0.02},
                        daemon=True)
        thread.start()
        try:
            conn = make_conn(http.server_port)
            status, _, _ = call(conn, 'GET', '/patch/nope')
            self.assertEqual(status, 404)
            status, _, _ = call(conn, 'PUT', '/patch/x?base=y', b'{}',
                                {'Content-Type': 'application/json'})
            self.assertEqual(status, 404)
            conn.close()
        finally:
            http.shutdown()
            thread.join(timeout=5)
            http.server_close()

    def test_creation_validation_and_idempotent_retry(self):
        self.write_packs()
        port = self.start()
        conn = make_conn(port)
        view = self.view(conn)
        new_a = b'NEW-A-BYTES' * 4
        manifest = self.manifest({'3/5': (self.old_a, new_a)})
        payload = json.dumps(manifest).encode()

        # Malformed id / view / query -> 422.
        self.assertEqual(call(conn, 'PUT', '/patch/bad!id?base=' + view,
                              payload, {'Content-Type': 'application/json'})[0], 422)
        self.assertEqual(call(conn, 'PUT', f'/patch/p1?base=bad%20view',
                              payload, {'Content-Type': 'application/json'})[0], 422)
        self.assertEqual(call(conn, 'PUT', f'/patch/p1', payload,
                              {'Content-Type': 'application/json'})[0], 422)
        self.assertEqual(call(conn, 'PUT', f'/patch/p1?base={view}&extra=1',
                              payload, {'Content-Type': 'application/json'})[0], 422)
        # Stale base -> 409 and the current view is reported.
        status, headers, body = call(
            conn, 'PUT', '/patch/p1?base=000000000000000000000000',
            payload, {'Content-Type': 'application/json'})
        self.assertEqual(status, 409)
        self.assertEqual(headers['X-Tile-View'], view)
        # Malformed manifests -> 422.
        for bad in (b'not-json', b'[]', b'{}'):
            status, _, _ = call(conn, 'PUT', f'/patch/p1?base={view}', bad,
                                {'Content-Type': 'application/json'})
            self.assertEqual(status, 422, bad)
        too_many = {f'{i}/0': {'old': 'a' * 64, 'new': 'b' * 64, 'size': 1}
                    for i in range(17)}
        status, _, _ = call(conn, 'PUT', f'/patch/p1?base={view}',
                             json.dumps(too_many).encode(),
                             {'Content-Type': 'application/json'})
        self.assertEqual(status, 422)
        bad_digest = dict(manifest)
        bad_digest['3/5'] = {**manifest['3/5'], 'old': 'A' * 64}
        status, _, _ = call(conn, 'PUT', f'/patch/p1?base={view}',
                            json.dumps(bad_digest).encode(),
                            {'Content-Type': 'application/json'})
        self.assertEqual(status, 422)
        bad_size = dict(manifest)
        bad_size['3/5'] = {**manifest['3/5'], 'size': 0}
        status, _, _ = call(conn, 'PUT', f'/patch/p1?base={view}',
                            json.dumps(bad_size).encode(),
                            {'Content-Type': 'application/json'})
        self.assertEqual(status, 422)
        bad_size2 = dict(manifest)
        bad_size2['3/5'] = {**manifest['3/5'], 'size': True}
        status, _, _ = call(conn, 'PUT', f'/patch/p1?base={view}',
                            json.dumps(bad_size2).encode(),
                            {'Content-Type': 'application/json'})
        self.assertEqual(status, 422)
        # Old digest mismatch / missing coordinate -> 409.
        wrong_old = dict(manifest)
        wrong_old['3/5'] = {**manifest['3/5'], 'old': '0' * 64}
        status, _, body = call(conn, 'PUT', f'/patch/p1?base={view}',
                               json.dumps(wrong_old).encode(),
                               {'Content-Type': 'application/json'})
        self.assertEqual(status, 409, body)
        missing_key = {'1/1': manifest['3/5']}
        status, _, body = call(conn, 'PUT', f'/patch/p1?base={view}',
                               json.dumps(missing_key).encode(),
                               {'Content-Type': 'application/json'})
        self.assertEqual(status, 409, body)

        # Fresh creation -> 201.
        self.create_patch(conn, 'p1', view, manifest)
        # Exact retry -> 200 even after the view moves.
        status, _, _ = call(conn, 'POST', '/activate?version=v2&expected=v1')
        self.assertEqual(status, 200)
        status, _, _ = call(conn, 'PUT', f'/patch/p1?base={view}', payload,
                            {'Content-Type': 'application/json'})
        self.assertEqual(status, 200)
        # Same id, different content -> 409.
        changed = {'3/5': {**manifest['3/5'], 'size': len(new_a) + 1}}
        status, _, _ = call(conn, 'PUT', f'/patch/p1?base={view}',
                            json.dumps(changed).encode(),
                            {'Content-Type': 'application/json'})
        self.assertEqual(status, 409)
        # Another id cannot occupy the directory.
        status, _, _ = call(conn, 'PUT', f'/patch/p2?base={view}', payload,
                            {'Content-Type': 'application/json'})
        self.assertEqual(status, 409)
        # Delete releases the slot.
        self.assertEqual(call(conn, 'DELETE', '/patch/p1')[0], 204)
        # The current view is v2 (3/5 changed), so build a matching manifest.
        manifest_v2 = {'3/5': {'old': sha(self.v2_a), 'new': sha(new_a),
                              'size': len(new_a)}}
        self.create_patch(conn, 'p2', self.view(conn), manifest_v2)
        conn.close()

    def test_unknown_revision_is_404(self):
        self.write_packs()
        port = self.start()
        conn = make_conn(port)
        self.assertEqual(call(conn, 'GET', '/patch/ghost')[0], 404)
        self.assertEqual(call(conn, 'DELETE', '/patch/ghost')[0], 404)
        self.assertEqual(call(conn, 'PUT', '/patch/ghost/3/5?at=0', b'x')[0], 404)
        self.assertEqual(call(conn, 'POST', '/patch/ghost/apply?version=x')[0], 404)
        conn.close()


class SegmentTests(PatchTestBase):
    def setUp(self):
        super().setUp()
        self.write_packs()
        self.port = self.start()
        self.conn = make_conn(self.port)
        self.base_view = self.view(self.conn)
        self.new_a = bytes(range(256)) * 4  # 1024 bytes
        self.new_b = b'B' * 500
        self.manifest = self.manifest({'3/5': (self.old_a, self.new_a),
                                       '4/5': (self.old_b, self.new_b)})
        self.create_patch(self.conn, 'seg', self.base_view, self.manifest)

    def tearDown(self):
        self.conn.close()
        super().tearDown()

    def test_invalid_ranges_and_coordinates(self):
        self.assertEqual(call(self.conn, 'PUT', '/patch/seg/3/5?at=-1', b'x')[0], 422)
        self.assertEqual(call(self.conn, 'PUT', '/patch/seg/3/5?at=nope', b'x')[0], 422)
        self.assertEqual(call(self.conn, 'PUT', '/patch/seg/3/5?at=0', b'')[0], 422)
        # at + length exceeds the declared replacement size.
        self.assertEqual(call(self.conn, 'PUT', f'/patch/seg/3/5?at=1000',
                              b'x' * 100)[0], 422)
        # Coordinate exists in the pack but not in this revision.
        self.assertEqual(call(self.conn, 'PUT', '/patch/seg/9/9?at=0', b'x')[0], 422)
        # Malformed coordinate path.
        self.assertEqual(call(self.conn, 'PUT', '/patch/seg/bad?at=0', b'x')[0], 422)

    def test_overlapping_out_of_order_segments_merge_and_conflict_is_atomic(self):
        # Out-of-order segments whose union grows three times, with overlaps.
        self.put_segment(self.conn, 'seg', '3/5', 500, self.new_a[500:800])   # [500,800)
        self.put_segment(self.conn, 'seg', '3/5', 0, self.new_a[:600])      # [0,600)
        # [700,1024) overlaps [500,800) on [700,800) and extends the tail.
        self.put_segment(self.conn, 'seg', '3/5', 700, self.new_a[700:])
        status, _, body = call(self.conn, 'GET', '/patch/seg')
        desc = json.loads(body)
        self.assertEqual(desc['3/5'], [[0, 1024]])
        self.assertEqual(desc['4/5'], [])

        # Conflict at absolute 610, which is already confirmed by [0,600) and
        # the merge; the whole request is rejected and coverage stays complete.
        bad = bytearray(self.new_a[600:900])
        bad[10] ^= 0xFF  # absolute 610
        status, _, body = call(self.conn, 'PUT', '/patch/seg/3/5?at=600', bytes(bad))
        self.assertEqual(status, 409, body)
        status, _, body = call(self.conn, 'GET', '/patch/seg')
        self.assertEqual(json.loads(body)['3/5'], [[0, 1024]])

        # Identical retry of an already-covered segment is a duplicate 204 and
        # does not move the coverage counter (three genuine additions).
        self.put_segment(self.conn, 'seg', '3/5', 0, self.new_a[:600])
        state = json.loads((self.patch_dir / 'patch.json').read_text())
        self.assertEqual(state['adds'], 3)

    def test_truncated_body_adds_no_coverage(self):
        line = raw_truncated(self.port, '/patch/seg/4/5?at=0', 5000,
                             self.new_b[:100])
        self.assertTrue(line.startswith('HTTP/1.1 422'), line)
        status, _, body = call(self.conn, 'GET', '/patch/seg')
        self.assertEqual(json.loads(body)['4/5'], [])

    def test_sixty_four_addition_cap_returns_507_and_duplicates_are_free(self):
        # The shared setUp revision occupies the single slot; release it.
        self.assertEqual(call(self.conn, 'DELETE', '/patch/seg')[0], 204)
        # A fresh single-coordinate revision with a 100-byte replacement.
        conn = make_conn(self.port)
        view = self.view(conn)
        data = bytes((i * 37) % 256 for i in range(100))
        manifest = {'4/5': {'old': sha(self.old_b), 'new': sha(data), 'size': 100}}
        self.create_patch(conn, 'cap', view, manifest)
        for offset in range(64):  # 64 distinct one-byte additions
            self.put_segment(conn, 'cap', '4/5', offset, data[offset:offset + 1])
        # The 65th new coverage addition is refused with 507.
        status, _, body = call(conn, 'PUT', '/patch/cap/4/5?at=64', data[64:65])
        self.assertEqual(status, 507, body)
        status, _, body = call(conn, 'GET', '/patch/cap')
        self.assertEqual(json.loads(body)['4/5'], [[0, 64]])
        # A duplicate byte at an already confirmed offset still succeeds.
        self.put_segment(conn, 'cap', '4/5', 0, data[0:1])
        state = json.loads((self.patch_dir / 'patch.json').read_text())
        self.assertEqual(state['adds'], 64)
        conn.close()


class PersistenceAndApplyTests(PatchTestBase):
    def test_reopen_preserves_bytes_and_coverage_then_apply(self):
        self.write_packs()
        port = self.start()
        conn = make_conn(port)
        view = self.view(conn)
        new_a = bytes((i * 13) % 256 for i in range(300))
        new_b = b'Q' * 400
        manifest = self.manifest({'3/5': (self.old_a, new_a),
                                  '4/5': (self.old_b, new_b)})
        self.create_patch(conn, 'reopen', view, manifest)
        self.put_segment(conn, 'reopen', '3/5', 0, new_a[:200])
        self.put_segment(conn, 'reopen', '4/5', 100, new_b[100:])
        conn.close()
        # Graceful close, then reopen the same directory like a restart.
        self._http.shutdown()
        self._thread.join(timeout=5)
        self._http.server_close()
        self._http = None

        port2 = self.start()
        conn = make_conn(port2)
        status, _, body = call(conn, 'GET', '/patch/reopen')
        desc = json.loads(body)
        self.assertEqual(desc, {'3/5': [[0, 200]], '4/5': [[100, 400]]})
        # On-disk confirmed prefixes survive.
        self.assertEqual((self.patch_dir / 'patch_3_5.bin').read_bytes()[:200],
                         new_a[:200])
        self.assertEqual((self.patch_dir / 'patch_4_5.bin').read_bytes()[100:400],
                         new_b[100:])
        # Complete both coordinates with overlapping retries/new tails.
        self.put_segment(conn, 'reopen', '3/5', 150, new_a[150:])
        self.put_segment(conn, 'reopen', '4/5', 0, new_b[:300])
        status, _, body = call(conn, 'GET', '/patch/reopen')
        self.assertEqual(json.loads(body), {'3/5': [[0, 300]], '4/5': [[0, 400]]})
        # Apply against the restarted initial pack.
        status, headers, body = call(conn, 'POST',
                                     '/patch/reopen/apply?version=merged')
        self.assertEqual(status, 200, body)
        self.assertEqual(body, b'merged')
        merged_view = headers['X-Tile-View']
        status, headers, data = call(conn, 'GET', '/tile/3/5')
        self.assertEqual((status, data), (200, new_a))
        self.assertEqual(headers['X-Tile-View'], merged_view)
        self.assertEqual(headers['ETag'], f'"{sha(new_a)}"')
        status, _, data = call(conn, 'GET', '/tile/4/5')
        self.assertEqual(data, new_b)
        conn.close()

    def test_apply_rejects_drift_then_succeeds_after_unrelated_pack(self):
        self.write_packs()
        port = self.start()
        conn = make_conn(port)
        view = self.view(conn)
        new_a = b'REPLACED-A' * 10
        new_b = b'REPLACED-B' * 10
        manifest = self.manifest({'3/5': (self.old_a, new_a),
                                  '4/5': (self.old_b, new_b)})
        self.create_patch(conn, 'drill', view, manifest)
        self.put_segment(conn, 'drill', '3/5', 0, new_a)
        self.put_segment(conn, 'drill', '4/5', 0, new_b)

        # v2 changes one revision coordinate and the unrelated coordinate.
        self.assertEqual(call(conn, 'POST', '/activate?version=v2&expected=v1')[0], 200)
        status, _, body = call(conn, 'POST',
                                '/patch/drill/apply?version=merged-a')
        self.assertEqual(status, 409, body)
        # Current view and both v2 changes are untouched.
        status, headers, body = call(conn, 'GET', '/generation')
        self.assertEqual(body, b'v2')
        view_v2 = headers['X-Tile-View']
        self.assertEqual(call(conn, 'GET', '/tile/3/5')[2], self.v2_a)
        self.assertEqual(call(conn, 'GET', '/tile/9/9')[2], self.v2_u)

        # v3 changes only the unrelated coordinate; R0 is back to old bytes.
        status, _, _ = call(conn, 'POST', '/activate?version=v3&expected=v2')
        self.assertEqual(status, 200)
        self.assertEqual(call(conn, 'GET', '/tile/3/5')[2], self.old_a)
        self.assertEqual(call(conn, 'GET', '/tile/9/9')[2], self.v3_u)

        status, headers, body = call(conn, 'POST',
                                     '/patch/drill/apply?version=merged')
        self.assertEqual(status, 200, body)
        self.assertEqual(body, b'merged')
        merged_view = headers['X-Tile-View']
        # One connection reads replacements and the independent change.
        reader = make_conn(port)
        try:
            status, h, data = call(reader, 'GET', '/tile/3/5')
            self.assertEqual((status, data, h['X-Tile-View']),
                             (200, new_a, merged_view))
            status, h, data = call(reader, 'GET', '/tile/4/5')
            self.assertEqual((status, data), (200, new_b))
            status, h, data = call(reader, 'GET', '/tile/9/9')
            self.assertEqual((status, data, h['X-Tile-View']),
                             (200, self.v3_u, merged_view))
            # Old rollback entry restores the pack that was current at apply.
            status, headers, body = call(
                reader, 'POST',
                f'/rollback?expected={merged_view}&tile=3%2F5')
            self.assertEqual(status, 200, body)
            self.assertEqual(body, b'v3')
            rb_view = headers['X-Tile-View']
            self.assertNotEqual(rb_view, merged_view)
            self.assertEqual(call(reader, 'GET', '/tile/3/5')[2], self.old_a)
            self.assertEqual(call(reader, 'GET', '/tile/9/9')[2], self.v3_u)
            # Withdrawn merged view keeps healthy coordinates.
            status, _, data = call(reader, 'GET', f'/tile/4/5?view={merged_view}')
            self.assertEqual((status, data), (200, new_b))
            # Reported coordinate conflicts against the current rollback view.
            status, headers, _ = call(reader, 'GET',
                                      f'/tile/3/5?view={merged_view}')
            self.assertEqual(status, 409)
            self.assertEqual(headers['X-Tile-View'], rb_view)
        finally:
            reader.close()
        # Revision remains queryable and is then released.
        self.assertEqual(call(conn, 'GET', '/patch/drill')[0], 200)
        self.assertEqual(call(conn, 'DELETE', '/patch/drill')[0], 204)
        self.assertEqual(call(conn, 'GET', '/patch/drill')[0], 404)
        conn.close()

    def test_apply_rejects_incomplete_and_bad_new_digest(self):
        self.write_packs()
        port = self.start()
        conn = make_conn(port)
        view = self.view(conn)
        new_a = b'x' * 100
        manifest = self.manifest({'3/5': (self.old_a, new_a)})
        # Deliberately wrong expected new digest.
        manifest['3/5']['new'] = 'f' * 64
        self.create_patch(conn, 'badnew', view, manifest)
        self.put_segment(conn, 'badnew', '3/5', 0, new_a[:40])
        status, _, body = call(conn, 'POST',
                               '/patch/badnew/apply?version=m')
        self.assertEqual(status, 422, body)
        self.assertIn(b'incomplete', body)
        self.put_segment(conn, 'badnew', '3/5', 0, new_a)
        status, _, body = call(conn, 'POST',
                               '/patch/badnew/apply?version=m')
        self.assertEqual(status, 422, body)
        self.assertIn(b'digest', body)
        # Current view untouched.
        self.assertEqual(call(conn, 'GET', '/generation')[2], b'v1')
        conn.close()

    def test_apply_rejects_merged_pack_over_limit(self):
        self.write_packs()
        port = self.start()
        conn = make_conn(port)
        view = self.view(conn)
        new_a = b'z' * 100
        manifest = self.manifest({'3/5': (self.old_a, new_a)})
        self.create_patch(conn, 'big', view, manifest)
        self.put_segment(conn, 'big', '3/5', 0, new_a)
        original_limit = tile_origin.MAX_TOTAL
        tile_origin.MAX_TOTAL = 10
        try:
            status, _, body = call(conn, 'POST', '/patch/big/apply?version=m')
        finally:
            tile_origin.MAX_TOTAL = original_limit
        self.assertEqual(status, 422, body)
        self.assertEqual(call(conn, 'GET', '/generation')[2], b'v1')
        conn.close()

    def test_held_tile_is_delivered_under_pre_apply_view(self):
        self.write_packs()
        admitted, release, armed = Event(), Event(), [True]

        def before_tile(version, key):
            if version == 'v1' and key == '3/5' and armed:
                armed.pop()
                admitted.set()
                if not release.wait(5):
                    raise TimeoutError('tile latch did not open')

        port = self.start(before_tile=before_tile)
        operator = make_conn(port)
        reader = make_conn(port)
        view_v1 = self.view(operator)
        new_a = b'APPLIED-A' * 20
        manifest = self.manifest({'3/5': (self.old_a, new_a)})
        self.create_patch(operator, 'hold', view_v1, manifest)
        self.put_segment(operator, 'hold', '3/5', 0, new_a)

        with ThreadPoolExecutor(1) as pool:
            held = pool.submit(call, reader, 'GET', '/tile/3/5')
            self.assertTrue(admitted.wait(3))
            status, headers, body = call(operator, 'POST',
                                         '/patch/hold/apply?version=merged')
            self.assertEqual(status, 200, body)
            merged_view = headers['X-Tile-View']
            release.set()
            status, headers, data = held.result(timeout=5)
            self.assertEqual((status, headers['X-Tile-Generation'],
                             headers['X-Tile-View'], data),
                             (200, 'v1', view_v1, self.old_a))
            # The same connection now reads the published merged view.
            status, headers, data = call(reader, 'GET', '/tile/3/5')
            self.assertEqual((status, headers['X-Tile-Generation'],
                              headers['X-Tile-View'], data),
                             (200, 'merged', merged_view, new_a))
        operator.close()
        reader.close()


class BudgetTests(PatchTestBase):
    def test_sixteen_256k_items_stay_under_five_mib_st_blocks(self):
        keys = [f'{x}/{y}' for x in range(4) for y in range(4)]
        old_tiles = {k: b'old-' + k.encode() for k in keys}
        write_pack(self.root, 'v1', old_tiles)
        news = {}
        for i, k in enumerate(keys):
            block = hashlib.sha256(f'budget-{i}'.encode()).digest()
            payload = bytearray()
            while len(payload) < 256 * 1024:
                block = hashlib.sha256(block + str(i).encode()).digest()
                payload.extend(block)
            news[k] = bytes(payload[:256 * 1024])
        port = self.start()
        conn = make_conn(port, timeout=15)
        view = self.view(conn)
        manifest = {k: {'old': sha(old_tiles[k]), 'new': sha(news[k]),
                        'size': 256 * 1024} for k in keys}
        self.create_patch(conn, 'budget', view, manifest)
        for k in keys:
            self.put_segment(conn, 'budget', k, 0, news[k][:180000])
            self.put_segment(conn, 'budget', k, 100000, news[k][100000:])
        status, _, body = call(conn, 'GET', '/patch/budget')
        self.assertEqual(status, 200)
        self.assertTrue(all(iv == [[0, 256 * 1024]]
                            for iv in json.loads(body).values()))
        used = allocated_bytes(self.patch_dir)
        self.assertLessEqual(used, 5 * 1024 * 1024, used)
        # Data alone is exactly 4 MiB of allocated blocks plus small state.
        self.assertGreaterEqual(used, 4 * 1024 * 1024)
        conn.close()


if __name__ == '__main__':
    unittest.main()
