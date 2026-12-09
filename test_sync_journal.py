"""Tests for the persistent /sync transition journal (server(..., journal_dir))."""
import base64
import hashlib
import json
import os
import shutil
import socket
import stat
import struct
import threading
import unittest
import time
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory

from scenario import write_pack
from tile_origin import server

LIMIT = 10 * 1024 * 1024
TILE = 256 * 1024
REGION_OFF = 4096
REGION_LEN = 4096


def pgm(tag):
    return b'P5\n2 1\n255\n' + bytes([tag & 0xff, (tag ^ 0xff) & 0xff])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def call(port, path, method='GET', body=None, headers=None):
    conn = HTTPConnection('127.0.0.1', port, timeout=15)
    conn.request(method, path, body=body, headers=headers or {})
    response = conn.getresponse()
    data = response.read()
    hdrs = {k.lower(): v for k, v in response.getheaders()}
    conn.close()
    return response.status, hdrs, data


def raw_headers(port, target):
    """Open a raw connection and read just the response head block."""
    sock = socket.create_connection(('127.0.0.1', port), timeout=15)
    sock.sendall(
        f'GET {target} HTTP/1.1\r\nHost: 127.0.0.1\r\n'
        'Connection: close\r\n\r\n'.encode('ascii'))
    buf = b''
    while b'\r\n\r\n' not in buf:
        chunk = sock.recv(65536)
        if not chunk:
            break
        buf += chunk
    head, _sep, prefix = buf.partition(b'\r\n\r\n')
    lines = head.split(b'\r\n')
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        name, _colon, value = line.partition(b':')
        headers[name.lower().strip().decode('latin-1')] = \
            value.strip().decode('latin-1')
    return sock, status, headers, prefix


def read_exact(sock, headers, prefix):
    length = int(headers['content-length'])
    data = prefix
    sock.settimeout(15)
    while len(data) < length:
        chunk = sock.recv(min(1 << 20, length - len(data)))
        if not chunk:
            break
        data += chunk
    assert len(data) == length
    return data


def alloc_bytes(jdir):
    total = 0
    inodes = set()
    for path in Path(jdir).rglob('*'):
        try:
            st = path.stat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode) and st.st_ino not in inodes:
            inodes.add(st.st_ino)
            total += st.st_blocks * 512
    # Deleted journal files still held open by this process are counted too.
    fd_dir = Path(f'/proc/self/fd')
    if fd_dir.is_dir():
        for fd_path in fd_dir.iterdir():
            try:
                target = os.readlink(fd_path)
                st = os.stat(fd_path)
            except OSError:
                continue
            if str(jdir) in target and '(deleted)' in target \
                    and st.st_ino not in inodes:
                inodes.add(st.st_ino)
                total += st.st_blocks * 512
    return total


class JournalTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / 'root'
        self.jdir = self.tmp / 'journal'
        self.root.mkdir()
        self.http = None
        self.thread = None

    def tearDown(self):
        self.stop_server()
        self._tmp.cleanup()

    def start_server(self, version='v1', journal=True, **kwargs):
        journal_dir = self.jdir if journal else None
        self.http = server(self.root, version, port=0,
                           journal_dir=journal_dir, **kwargs)
        self.thread = threading.Thread(
            target=self.http.serve_forever,
            kwargs={'poll_interval': 0.02}, daemon=True)
        self.thread.start()
        return self.http.server_port

    def stop_server(self):
        if self.http is not None:
            self.http.shutdown()
            if self.thread is not None:
                self.thread.join(timeout=5)
            self.http.server_close()
            self.http = None
            self.thread = None

    def generation(self, port):
        status, headers, body = call(port, '/generation')
        self.assertEqual(status, 200)
        return headers['x-tile-view'], body

    def activate(self, port, version, expected):
        status, headers, body = call(
            port, f'/activate?version={version}&expected={expected}', 'POST')
        self.assertEqual(status, 200, body)
        return headers['x-tile-view']

    def sync(self, port, view):
        return call(port, f'/sync?from={view}')

    def small_packs(self):
        a0, a1, a2, a3 = (pgm(0x10), pgm(0x20), pgm(0x30), pgm(0x40))
        stable = pgm(0x77)
        d0, d1 = pgm(0x50), pgm(0x51)
        e1, e2 = pgm(0x60), pgm(0x61)
        write_pack(self.root, 'v1', {'1/0': a0, '2/0': stable, '3/0': d0})
        write_pack(self.root, 'v2', {'1/0': a1, '2/0': stable, '4/0': e1})
        write_pack(self.root, 'v3',
                   {'1/0': a2, '2/0': stable, '3/0': d1, '4/0': e1})
        write_pack(self.root, 'v4',
                   {'1/0': a3, '2/0': stable, '3/0': d1, '5/0': e2})
        return {
            'v1': {'1/0': a0, '2/0': stable, '3/0': d0},
            'v2': {'1/0': a1, '2/0': stable, '4/0': e1},
            'v3': {'1/0': a2, '2/0': stable, '3/0': d1, '4/0': e1},
            'v4': {'1/0': a3, '2/0': stable, '3/0': d1, '5/0': e2},
        }

    @staticmethod
    def expected_changes(old, new):
        changes = {}
        for key in sorted(set(old) | set(new),
                          key=lambda k: (int(k.split('/')[0]),
                                         int(k.split('/')[1]))):
            if key not in new:
                changes[key] = None
            elif key not in old or old[key] != new[key]:
                changes[key] = base64.b64encode(new[key]).decode()
        return changes


class DisabledTests(JournalTestBase):
    def test_sync_route_404_without_journal_dir(self):
        write_pack(self.root, 'v1', {'1/0': pgm(0x12)})
        port = self.start_server(journal=False)
        status, _h, _b = call(port, '/sync?from=whatever')
        self.assertEqual(status, 404)


class SyncProtocolTests(JournalTestBase):
    def test_contract_rotation_204_410_422(self):
        packs = self.small_packs()
        port = self.start_server()
        v0, body = self.generation(port)
        self.assertEqual(body, b'v1')
        # The initial view is the current cursor -> 204.
        status, headers, _body = self.sync(port, v0)
        self.assertEqual(status, 204)
        self.assertEqual(headers['x-tile-view'], v0)

        v1 = self.activate(port, 'v2', 'v1')
        v2 = self.activate(port, 'v3', 'v2')
        v3 = self.activate(port, 'v4', 'v3')
        self.assertNotIn(v0, (v1, v2, v3))
        self.assertNotEqual(v1, v2)
        self.assertNotEqual(v2, v3)

        # Three transitions rotated T1 out; the initial cursor is expired.
        status, headers, body = self.sync(port, v0)
        self.assertEqual(status, 410)
        self.assertEqual(headers['x-tile-view'], v3)
        self.assertEqual(body, b'sync cursor expired or unknown')

        # The two retained cursors deliver exactly their next transition.
        status, headers, body = self.sync(port, v1)
        self.assertEqual(status, 200)
        self.assertEqual(headers['x-tile-view'], v2)
        t2 = json.loads(body)
        self.assertEqual((t2['from'], t2['to']), (v1, v2))
        self.assertEqual(t2['changes'],
                         self.expected_changes(packs['v2'], packs['v3']))
        # 4/0 is byte-identical between v2 and v3 -> omitted; 3/0 added back.
        self.assertNotIn('4/0', t2['changes'])
        self.assertEqual(base64.b64decode(t2['changes']['3/0']), packs['v3']['3/0'])

        status, headers, body = self.sync(port, v2)
        self.assertEqual(status, 200)
        self.assertEqual(headers['x-tile-view'], v3)
        t3 = json.loads(body)
        self.assertEqual((t3['from'], t3['to']), (v2, v3))
        self.assertEqual(t3['changes'],
                         self.expected_changes(packs['v3'], packs['v4']))
        self.assertIsNone(t3['changes']['4/0'])  # deleted in T3
        self.assertEqual(base64.b64decode(t3['changes']['5/0']), packs['v4']['5/0'])
        self.assertNotIn('2/0', t3['changes'])  # stable coordinate omitted

        # Current view -> 204 with the current header.
        status, headers, _body = self.sync(port, v3)
        self.assertEqual(status, 204)
        self.assertEqual(headers['x-tile-view'], v3)

        # Unknown but well-formed identifiers are 410 with current header.
        status, headers, _body = self.sync(port, 'A' * 22)
        self.assertEqual(status, 410)
        self.assertEqual(headers['x-tile-view'], v3)

        # Malformed / duplicate / missing parameters are 422.
        for query in ('from=bad!', 'from=', 'from=' + 'B' * 65,
                      f'from={v1}&from={v2}', f'from={v1}&x=1',
                      'from', ''):
            status, _h, body = call(port, '/sync?' + query)
            self.assertEqual(status, 422, (query, status, body))

    def test_paused_first_transition_survives_rotation_and_disconnect_retry(self):
        packs = self.small_packs()
        port = self.start_server()
        v0, _ = self.generation(port)
        v1 = self.activate(port, 'v2', 'v1')

        # First catch-up: headers arrive, body is left unread.
        sock, status, headers, prefix = raw_headers(port, f'/sync?from={v0}')
        self.assertEqual(status, 200)
        self.assertEqual(headers['x-tile-view'], v1)
        self.assertIn('content-length', headers)

        # Two more publications rotate the first transition out of new requests.
        v2 = self.activate(port, 'v3', 'v2')
        v3 = self.activate(port, 'v4', 'v3')
        status, h, _b = self.sync(port, v0)
        self.assertEqual(status, 410)
        self.assertEqual(h['x-tile-view'], v3)

        # The paused response still promises and delivers the complete T1.
        body = read_exact(sock, headers, prefix)
        sock.close()
        t1 = json.loads(body)
        self.assertEqual((t1['from'], t1['to']), (v0, v1))
        self.assertEqual(t1['changes'],
                         self.expected_changes(packs['v1'], packs['v2']))
        self.assertIsNone(t1['changes']['3/0'])  # first round deletes it
        self.assertEqual(base64.b64decode(t1['changes']['4/0']), packs['v2']['4/0'])
        self.assertNotIn('2/0', t1['changes'])

        # A mid-body disconnect on the V1 cursor, then the same cursor retries.
        dsock, dstatus, dhdr, dprefix = raw_headers(port, f'/sync?from={v1}')
        self.assertEqual(dstatus, 200)
        try:
            dsock.recv(4096)
        except OSError:
            pass
        dsock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                         struct.pack('ii', 1, 0))
        dsock.close()
        time.sleep(0.3)
        status, _h, retry_body = self.sync(port, v1)
        self.assertEqual(status, 200)
        retry = json.loads(retry_body)
        expected_t2 = self.expected_changes(packs['v2'], packs['v3'])
        self.assertEqual(retry['changes'], expected_t2)
        self.assertEqual((retry['from'], retry['to']), (v1, v2))


class RestartRecoveryTests(JournalTestBase):
    def test_reopen_from_journal_after_source_moved(self):
        packs = self.small_packs()
        port = self.start_server()
        v0, _ = self.generation(port)
        v1 = self.activate(port, 'v2', 'v1')
        v2 = self.activate(port, 'v3', 'v2')
        v3 = self.activate(port, 'v4', 'v3')
        # Sanity: journal state is on disk before the restart.
        self.assertTrue((self.jdir / 'journal-state.json').is_file())
        self.stop_server()

        # The original source package root is moved away entirely.
        moved = self.tmp / 'root_moved'
        shutil.move(str(self.root), str(moved))
        self.assertFalse(self.root.exists())

        # Reopen with the same original arguments (root path, initial version,
        # journal directory); recovery must use only the journal.
        port2 = self.start_server()
        view, body = self.generation(port2)
        self.assertEqual(body, b'v4')
        self.assertEqual(view, v3)  # exact last receipted view identity

        status, _h, data = call(port2, '/tile/1/0')
        self.assertEqual(status, 200)
        self.assertEqual(data, packs['v4']['1/0'])
        status, _h, data = call(port2, '/tile/3/0')
        self.assertEqual((status, data), (200, packs['v4']['3/0']))
        status, _h, _b = call(port2, '/tile/4/0')
        self.assertEqual(status, 404)
        status, _h, data = call(port2, '/tile/5/0')
        self.assertEqual((status, data), (200, packs['v4']['5/0']))
        # The stable coordinate is served too.
        status, _h, data = call(port2, '/tile/2/0')
        self.assertEqual(data, packs['v4']['2/0'])

        status, h, _b = self.sync(port2, v0)
        self.assertEqual(status, 410)
        self.assertEqual(h['x-tile-view'], v3)
        status, _h, body = self.sync(port2, v1)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {
            'from': v1, 'to': v2,
            'changes': self.expected_changes(packs['v2'], packs['v3'])})
        status, _h, body = self.sync(port2, v2)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {
            'from': v2, 'to': v3,
            'changes': self.expected_changes(packs['v3'], packs['v4'])})
        status, h, _b = self.sync(port2, v3)
        self.assertEqual(status, 204)
        self.assertEqual(h['x-tile-view'], v3)
        # The initial view id is not among the retained starts anymore.
        status, _h, _b = self.sync(port2, v0)
        self.assertEqual(status, 410)


class IdentityAndFailureTests(JournalTestBase):
    def test_identical_bytes_new_name_still_rotates_view_with_empty_changes(self):
        tile = pgm(0x12)
        write_pack(self.root, 'v1', {'1/0': tile})
        write_pack(self.root, 'copy', {'1/0': tile})
        port = self.start_server()
        v0, _ = self.generation(port)
        v1 = self.activate(port, 'copy', 'v1')
        self.assertNotEqual(v1, v0)
        status, h, body = self.sync(port, v0)
        self.assertEqual(status, 200)
        self.assertEqual(h['x-tile-view'], v1)
        payload = json.loads(body)
        self.assertEqual(payload, {'from': v0, 'to': v1, 'changes': {}})
        status, _h, _b = self.sync(port, v1)
        self.assertEqual(status, 204)

    def test_validation_and_stale_publications_add_no_transition(self):
        tile = pgm(0x12)
        write_pack(self.root, 'v1', {'1/0': tile})
        write_pack(self.root, 'broken', {'1/0': tile}, damage=True)
        write_pack(self.root, 'v2', {'1/0': pgm(0x34)})
        port = self.start_server()
        v0, _ = self.generation(port)
        # Checksum failure -> 422, no transition.
        status, _h, body = call(
            port, '/activate?version=broken&expected=v1', 'POST')
        self.assertEqual(status, 422)
        self.assertIn(b'checksum mismatch', body)
        # Stale precondition (wrong current version name) -> 409, no transition.
        status, _h, _b = call(
            port, '/activate?version=v2&expected=wrong', 'POST')
        self.assertEqual(status, 409)
        status, _h, _b = self.sync(port, v0)
        self.assertEqual(status, 204)
        state = json.loads((self.jdir / 'journal-state.json').read_text())
        self.assertEqual(state['transitions'], [])
        self.assertEqual(state['current']['view'], v0)
        # A legal publication then records exactly one transition.
        v1 = self.activate(port, 'v2', 'v1')
        status, _h, body = self.sync(port, v0)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)['to'], v1)


class PublicationKindTests(JournalTestBase):
    def test_rollback_records_reverse_transition(self):
        a0, a1, stable = pgm(0x01), pgm(0x02), pgm(0x03)
        write_pack(self.root, 'v1', {'1/0': a0, '2/0': stable})
        write_pack(self.root, 'v2', {'1/0': a1, '2/0': stable})
        port = self.start_server()
        v0, _ = self.generation(port)
        v1 = self.activate(port, 'v2', 'v1')
        status, h, body = call(
            port, f'/rollback?expected={v1}&tile=1%2F0', 'POST')
        self.assertEqual(status, 200, body)
        self.assertEqual(body, b'v1')
        v2 = h['x-tile-view']
        self.assertNotIn(v2, (v0, v1))
        # T1 forward.
        status, _h, body = self.sync(port, v0)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)['changes']['1/0'],
                         base64.b64encode(a1).decode())
        # T2 is the rollback transition restoring the original bytes.
        status, h, body = self.sync(port, v1)
        self.assertEqual(status, 200)
        self.assertEqual(h['x-tile-view'], v2)
        t2 = json.loads(body)
        self.assertEqual((t2['from'], t2['to']), (v1, v2))
        self.assertEqual(base64.b64decode(t2['changes']['1/0']), a0)
        # Current tile is the restored one under the rollback view.
        status, h, data = call(port, '/tile/1/0')
        self.assertEqual((status, h['x-tile-view'], data), (200, v2, a0))

    def test_patch_apply_records_transition(self):
        old = b'P5\n4 1\n255\n' + bytes(range(4))
        new = b'P5\n4 1\n255\n' + bytes((i * 7) & 0xff for i in range(4))
        shared = pgm(0x55)
        write_pack(self.root, 'v1', {'3/5': old, '4/5': shared})
        port = self.start_server(patch_dir=self.tmp / 'patch')
        v0, _ = self.generation(port)
        manifest = {'3/5': {'old': sha(old), 'new': sha(new), 'size': len(new)}}
        status, _h, body = call(
            port, f'/patch/p1?base={v0}', 'PUT',
            json.dumps(manifest).encode(), {'Content-Type': 'application/json'})
        self.assertEqual(status, 201, body)
        status, _h, body = call(
            port, '/patch/p1/3/5?at=0', 'PUT', new,
            {'Content-Type': 'application/octet-stream'})
        self.assertEqual(status, 204, body)
        status, h, body = call(
            port, '/patch/p1/apply?version=merged', 'POST')
        self.assertEqual(status, 200, body)
        self.assertEqual(body, b'merged')
        v1 = h['x-tile-view']
        status, _h, body = self.sync(port, v0)
        self.assertEqual(status, 200)
        t1 = json.loads(body)
        self.assertEqual((t1['from'], t1['to']), (v0, v1))
        self.assertEqual(base64.b64decode(t1['changes']['3/5']), new)
        self.assertNotIn('4/5', t1['changes'])


def big_tile(key_index, version_index):
    base = hashlib.sha256(f'tile:{key_index}'.encode()).digest()
    data = bytearray((base * (TILE // 32 + 1))[:TILE])
    region = hashlib.sha256(
        f'region:{key_index}:{version_index}'.encode()).digest() * (REGION_LEN // 32)
    data[REGION_OFF:REGION_OFF + REGION_LEN] = region[:REGION_LEN]
    return bytes(data)


class BudgetTests(JournalTestBase):
    def test_four_256k_versions_stay_under_ten_mib(self):
        keys = [f'{i + 1}/0' for i in range(30)] + ['31/0']
        extras = ['32/0', '33/0', '34/0', '35/0']
        packs = {}
        for vi, version in enumerate(('v1', 'v2', 'v3', 'v4')):
            tiles = {key: big_tile(ki, vi) for ki, key in enumerate(keys[:30])}
            tiles['31/0'] = big_tile(999, 0)
            tiles[extras[vi]] = bytes((i * 13 + vi * 7919) & 0xff
                                      for i in range(TILE))
            packs[version] = tiles
            write_pack(self.root, version, tiles)
        port = self.start_server()
        v0, _ = self.generation(port)
        self.assertLessEqual(alloc_bytes(self.jdir), LIMIT)

        v1 = self.activate(port, 'v2', 'v1')
        self.assertLessEqual(alloc_bytes(self.jdir), LIMIT)

        # Paused first transition across the next two publications.
        sock, status, headers, prefix = raw_headers(port, f'/sync?from={v0}')
        self.assertEqual(status, 200)
        v2 = self.activate(port, 'v3', 'v2')
        self.assertLessEqual(alloc_bytes(self.jdir), LIMIT)
        v3 = self.activate(port, 'v4', 'v3')
        self.assertLessEqual(alloc_bytes(self.jdir), LIMIT)
        body = read_exact(sock, headers, prefix)
        sock.close()
        t1 = json.loads(body)
        self.assertEqual(len(t1['changes']), 32)
        self.assertIsNone(t1['changes']['32/0'])
        self.assertEqual(
            base64.b64decode(t1['changes']['1/0']), packs['v2']['1/0'])
        self.assertLessEqual(alloc_bytes(self.jdir), LIMIT)

        # Restart from the journal with the source root moved away.
        self.stop_server()
        shutil.move(str(self.root), str(self.tmp / 'root_moved'))
        port2 = self.start_server()
        view, gen_body = self.generation(port2)
        self.assertEqual((gen_body, view), (b'v4', v3))
        self.assertLessEqual(alloc_bytes(self.jdir), LIMIT)
        status, _h, body = self.sync(port2, v1)
        self.assertEqual(status, 200)
        t2 = json.loads(body)
        self.assertEqual(len(t2['changes']), 32)
        self.assertEqual(
            base64.b64decode(t2['changes']['30/0']), packs['v3']['30/0'])
        status, _h, body = self.sync(port2, v2)
        t3 = json.loads(body)
        self.assertIsNone(t3['changes']['34/0'])
        self.assertEqual(
            base64.b64decode(t3['changes']['35/0']), packs['v4']['35/0'])
        self.assertLessEqual(alloc_bytes(self.jdir), LIMIT)
        # Explicit final accounting with a small margin report.
        total = alloc_bytes(self.jdir)
        self.assertLessEqual(total, LIMIT)


if __name__ == '__main__':
    unittest.main()
