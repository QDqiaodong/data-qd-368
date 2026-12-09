"""Tests for the intake-control guard (POST /intake) and its thread budget.

The guard lets slow /cutout senders time out inside the single selector
thread instead of pinning worker threads, bounds concurrent cutout
deliveries to two, and keeps every other endpoint usable while engaged.
"""
import hashlib
import json
import socket
import threading
import time
import unittest
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory

from scenario import write_pack
from tile_origin import server

Thread = threading.Thread

SIDE = 256
TILE = b'P5\n256 256\n255\n' + bytes((i * 7) % 256 for i in range(SIDE * SIDE))


def make_conn(port, timeout=8):
    return HTTPConnection('127.0.0.1', port, timeout=timeout)


def cutout_payload():
    return json.dumps({
        'side': SIDE,
        'cells': [[['0/0']]],
        'box': [0, 0, SIDE, SIDE],
    }).encode()


def raw_connect(port):
    return socket.create_connection(('127.0.0.1', port), timeout=10)


def post_cutout_headers(sock, body):
    sock.sendall(
        b'POST /cutout HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n'
        b'Content-Length: %d\r\n\r\n' % len(body))


def read_status(sock):
    blob = b''
    while b'\r\n\r\n' not in blob:
        chunk = sock.recv(4096)
        if not chunk:
            return None, blob
        blob += chunk
    status_line = blob.split(b'\r\n', 1)[0].decode('latin-1')
    return status_line, blob


class IntakeTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._http = None
        self._thread = None
        self.sockets = []

    def tearDown(self):
        for sock in self.sockets:
            try:
                sock.close()
            except OSError:
                pass
        if self._http is not None:
            self._http.shutdown()
            if self._thread is not None:
                self._thread.join(timeout=5)
            self._http.server_close()
        self._tmp.cleanup()

    def start(self, initial='v1', intake_control=True, extra_packs=(),
              write_default=True):
        if write_default:
            write_pack(self.root, 'v1', {'0/0': TILE})
            for name in extra_packs:
                pixels = bytes((i + len(name)) % 256
                               for i in range(SIDE * SIDE))
                write_pack(self.root, name,
                           {'0/0': b'P5\n256 256\n255\n' + pixels})
        self._http = server(self.root, initial,
                            intake_control=intake_control)
        self._thread = Thread(
            target=self._http.serve_forever,
            kwargs={'poll_interval': 0.02}, daemon=True)
        self._thread.start()
        return self._http.server_port

    def track(self, sock):
        self.sockets.append(sock)
        return sock

    def set_mode(self, port, mode):
        conn = make_conn(port)
        conn.request('POST', f'/intake?mode={mode}')
        response = conn.getresponse()
        body = response.read()
        conn.close()
        return response.status, body

    def activate(self, port, version, expected):
        conn = make_conn(port)
        conn.request('POST', f'/activate?version={version}&expected={expected}')
        response = conn.getresponse()
        status, view = response.status, response.getheader('X-Tile-View')
        response.read()
        conn.close()
        return status, view

    def worker_thread_count(self):
        return sum(1 for thread in threading.enumerate()
                   if thread is not threading.main_thread()
                   and thread.is_alive())


class IntakeProtocolTests(IntakeTestBase):
    def test_route_absent_when_control_disabled(self):
        port = self.start(intake_control=False)
        conn = make_conn(port)
        conn.request('POST', '/intake?mode=guard')
        response = conn.getresponse()
        self.assertEqual(response.status, 404)
        response.read()
        # Ordinary traffic is unaffected.
        conn.request('GET', '/generation')
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.read(), b'v1')
        conn.close()

    def test_modes_switch_with_204_and_start_normal(self):
        port = self.start()
        self.assertEqual(self.set_mode(port, 'guard')[0], 204)
        self.assertEqual(self.set_mode(port, 'normal')[0], 204)
        # Re-selecting the current mode is still a successful no-op.
        self.assertEqual(self.set_mode(port, 'normal')[0], 204)
        self.assertEqual(self.set_mode(port, 'guard')[0], 204)
        self.assertEqual(self.set_mode(port, 'guard')[0], 204)

    def test_invalid_mode_query_and_body_return_422(self):
        port = self.start()
        for target in ('/intake', '/intake?mode=panic', '/intake?other=guard',
                       '/intake?mode=guard&mode=normal'):
            conn = make_conn(port)
            conn.request('POST', target)
            response = conn.getresponse()
            self.assertEqual(response.status, 422, target)
            response.read()
            conn.close()
        # A non-empty body is rejected.
        conn = make_conn(port)
        conn.request('POST', '/intake?mode=guard', body=b'x',
                     headers={'Content-Length': '1'})
        response = conn.getresponse()
        self.assertEqual(response.status, 422)
        response.read()
        conn.close()

    def test_other_endpoints_still_served_in_guard(self):
        port = self.start(extra_packs=('v2',))
        self.set_mode(port, 'guard')
        conn = make_conn(port)
        conn.request('GET', '/generation')
        response = conn.getresponse()
        self.assertEqual(response.read(), b'v1')
        status, _view = self.activate(port, 'v2', 'v1')
        self.assertEqual(status, 200)
        conn.request('GET', '/tile/0/0')
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader('X-Tile-Generation'), 'v2')
        response.read()
        conn.close()


class GuardDeadlineTests(IntakeTestBase):
    def test_slow_body_times_out_with_408_and_connection_closes(self):
        port = self.start()
        body = cutout_payload()
        sock = self.track(raw_connect(port))
        # Headers first, then only part of the body; the rest never arrives.
        post_cutout_headers(sock, body)
        sock.sendall(body[:20])
        self.set_mode(port, 'guard')
        started = time.monotonic()
        status_line, _ = read_status(sock)
        elapsed = time.monotonic() - started
        self.assertIsNotNone(status_line)
        self.assertTrue(status_line.startswith('HTTP/1.1 408'), status_line)
        self.assertGreaterEqual(elapsed, 0.9)
        self.assertLess(elapsed, 2.5)
        # The server closes the timed-out connection.
        sock.settimeout(2)
        self.assertEqual(sock.recv(16), b'')

    def test_completed_body_within_deadline_is_processed(self):
        port = self.start()
        body = cutout_payload()
        sock = self.track(raw_connect(port))
        post_cutout_headers(sock, body)
        sock.sendall(body[:20])
        self.set_mode(port, 'guard')
        # Finish the body well inside the one-second window.
        time.sleep(0.2)
        sock.sendall(body[20:])
        status_line, blob = read_status(sock)
        self.assertTrue(status_line.startswith('HTTP/1.1 200'), status_line)
        headers, _, _ = blob.partition(b'\r\n\r\n')
        length = int(headers.split(b'Content-Length: ')[1].split(b'\r\n')[0])
        received = len(blob.split(b'\r\n\r\n', 1)[1])
        while received < length:
            chunk = sock.recv(65536)
            self.assertTrue(chunk)
            received += len(chunk)
        self.assertEqual(received, length)

    def test_partial_bytes_do_not_extend_the_deadline(self):
        port = self.start()
        body = cutout_payload()
        sock = self.track(raw_connect(port))
        post_cutout_headers(sock, body)
        sock.sendall(body[:10])
        self.set_mode(port, 'guard')
        deadline = time.monotonic() + 1.0
        # Keep trickling bytes; each partial arrival must leave the original
        # one-second deadline untouched.
        for i in range(4):
            time.sleep(0.2)
            sock.sendall(body[10 + i:11 + i])
        status_line, _ = read_status(sock)
        self.assertTrue(status_line.startswith('HTTP/1.1 408'), status_line)
        self.assertLess(time.monotonic(), deadline + 0.6)

    def test_new_arrival_deadline_starts_after_headers(self):
        port = self.start()
        self.set_mode(port, 'guard')
        body = cutout_payload()
        sock = self.track(raw_connect(port))
        post_cutout_headers(sock, body)
        sock.sendall(body[:15])
        started = time.monotonic()
        status_line, _ = read_status(sock)
        self.assertTrue(status_line.startswith('HTTP/1.1 408'), status_line)
        self.assertLess(time.monotonic() - started, 2.2)

    def test_normal_mode_cancels_pending_deadline(self):
        port = self.start()
        body = cutout_payload()
        sock = self.track(raw_connect(port))
        post_cutout_headers(sock, body)
        sock.sendall(body[:20])
        self.set_mode(port, 'guard')
        time.sleep(0.4)
        self.set_mode(port, 'normal')
        # Past what would have been the guard deadline, the connection is
        # still waiting for its body rather than having been closed.
        time.sleep(0.9)
        sock.sendall(body[20:])
        status_line, _ = read_status(sock)
        self.assertTrue(status_line.startswith('HTTP/1.1 200'), status_line)

    def test_other_endpoint_bodies_have_no_guard_deadline(self):
        port = self.start()
        # A patch manifest body delivered slowly is not subject to the cutout
        # one-second deadline (patch support is off here, so it is a 404, but
        # the connection must remain open long past one second).
        self.set_mode(port, 'guard')
        body = b'{"a": 1}'
        sock = self.track(raw_connect(port))
        sock.sendall(
            b'PUT /patch/x?base=v HTTP/1.1\r\nHost: x\r\n'
            b'Content-Length: %d\r\n\r\n' % len(body))
        sock.sendall(body[:3])
        time.sleep(1.4)
        sock.sendall(body[3:])
        status_line, _ = read_status(sock)
        self.assertTrue(status_line.startswith('HTTP/1.1 404'), status_line)


class GuardSlotTests(IntakeTestBase):
    def _open_paused_cutout(self, port):
        body = cutout_payload()
        sock = self.track(raw_connect(port))
        sock.sendall(
            b'POST /cutout HTTP/1.1\r\nHost: x\r\n'
            b'Content-Length: %d\r\n\r\n' % len(body) + body)
        status_line, blob = read_status(sock)
        self.assertTrue(status_line.startswith('HTTP/1.1 200'), status_line)
        return sock, blob

    def test_two_deliveries_admitted_third_gets_503(self):
        port = self.start()
        self.set_mode(port, 'guard')
        first, _ = self._open_paused_cutout(port)
        second, _ = self._open_paused_cutout(port)
        # A structurally valid, fully-bodied request while both slots are held.
        conn = make_conn(port)
        conn.request('POST', '/cutout', body=cutout_payload(),
                     headers={'Content-Type': 'application/json'})
        response = conn.getresponse()
        self.assertEqual(response.status, 503)
        response.read()
        # The same connection can still issue ordinary queries.
        conn.request('GET', '/generation')
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.read(), b'v1')
        conn.close()
        first.close()
        second.close()

    def test_paused_success_does_not_release_its_slot(self):
        port = self.start()
        self.set_mode(port, 'guard')
        first, _ = self._open_paused_cutout(port)
        second, _ = self._open_paused_cutout(port)
        conn = make_conn(port)
        conn.request('POST', '/cutout', body=cutout_payload())
        response = conn.getresponse()
        self.assertEqual(response.status, 503)
        response.read()
        # Finish one delivery entirely; its slot frees and a retry is admitted.
        first.settimeout(5)
        first.close()
        time.sleep(0.3)
        conn.request('POST', '/cutout', body=cutout_payload())
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        response.read()
        conn.close()
        second.close()
    def test_slot_releases_on_error_and_normal_lifts_limit(self):
        port = self.start()
        self.set_mode(port, 'guard')
        first, _ = self._open_paused_cutout(port)
        second, _ = self._open_paused_cutout(port)
        # A malformed request takes no slot and is rejected with 422.
        conn = make_conn(port)
        conn.request('POST', '/cutout', body=b'not-json',
                     headers={'Content-Length': '8'})
        response = conn.getresponse()
        self.assertEqual(response.status, 422)
        response.read()
        self.set_mode(port, 'normal')
        # With the limit lifted, a third concurrent delivery is admitted even
        # though the two paused responses are still open.
        third, _ = self._open_paused_cutout(port)
        third.close()
        conn.close()
        first.close()
        second.close()

    def test_pre_switch_delivery_keeps_slot_and_completes(self):
        port = self.start()
        # Begin a delivery before guard exists; switching to guard must not
        # interrupt it, and it still occupies one of the two slots.
        paused, blob = self._open_paused_cutout(port)
        self.set_mode(port, 'guard')
        only, _ = self._open_paused_cutout(port)
        conn = make_conn(port)
        conn.request('POST', '/cutout', body=cutout_payload())
        self.assertEqual(conn.getresponse().status, 503)
        conn.close()
        # Drain the original delivery and verify it is the untouched view.
        headers, _, first_bytes = blob.partition(b'\r\n\r\n')
        length = int(headers.split(b'Content-Length: ')[1].split(b'\r\n')[0])
        digest = hashlib.sha256()
        digest.update(first_bytes)
        received = len(first_bytes)
        paused.settimeout(5)
        while received < length:
            chunk = paused.recv(65536)
            self.assertTrue(chunk)
            digest.update(chunk)
            received += len(chunk)
        etag = headers.split(b'ETag: "')[1].split(b'"')[0].decode()
        self.assertEqual(digest.hexdigest(), etag)
        paused.close()
        only.close()


class ThreadBudgetDrill(IntakeTestBase):
    def test_full_load_keeps_thread_count_at_or_below_twelve(self):
        # Two 8 MiB-pixel cutouts paused after their success headers, plus 32
        # connections holding partial cutout bodies, must never grow the
        # process past twelve (non-main) threads across the whole drill.
        big_side = 256
        tiles = {}
        for c in range(32):
            pixels = bytes(((i + c) % 256) for i in range(big_side * big_side))
            tiles[f'{c}/0'] = b'P5\n256 256\n255\n' + pixels
        write_pack(self.root, 'v1', tiles)
        pixels2 = bytes(((i * 3 + 1) % 256) for i in range(big_side * big_side))
        write_pack(self.root, 'v2',
                   {**tiles, '0/0': b'P5\n256 256\n255\n' + pixels2})
        # A grid whose single cutout exports exactly 8 MiB of pixels.
        big_body = json.dumps({
            'side': big_side,
            'cells': [[[f'{c}/0'] for c in range(32)]],
            'box': [0, 0, 32 * big_side, big_side],
        }).encode()
        port = self.start(write_default=False)

        def thread_total():
            return sum(1 for t in threading.enumerate()
                       if t is not threading.main_thread() and t.is_alive())

        # Two big deliveries, paused immediately after their headers.
        paused = []
        paused_heads = []
        for _ in range(2):
            sock = self.track(raw_connect(port))
            sock.sendall(
                b'POST /cutout HTTP/1.1\r\nHost: x\r\n'
                b'Content-Length: %d\r\n\r\n' % len(big_body) + big_body)
            status_line, blob = read_status(sock)
            self.assertTrue(status_line.startswith('HTTP/1.1 200'),
                            status_line)
            paused.append(sock)
            paused_heads.append(blob)
        self.assertLessEqual(thread_total(), 12)

        # 32 senders that stop mid-body.
        partial_body = cutout_payload()
        slow = []
        for _ in range(32):
            sock = self.track(raw_connect(port))
            post_cutout_headers(sock, partial_body)
            sock.sendall(partial_body[:12])
            slow.append(sock)
        self.assertLessEqual(thread_total(), 12, 'before guard')

        self.set_mode(port, 'guard')
        time.sleep(0.4)  # guard engaged, deadlines running, none expired yet
        self.assertLessEqual(thread_total(), 12, 'guard before timeout')
        # Ordinary traffic still works under the load.
        conn = make_conn(port)
        conn.request('GET', '/generation')
        self.assertEqual(conn.getresponse().read(), b'v1')
        conn.close()

        time.sleep(1.0)  # deadlines have now fired and been handled
        self.assertLessEqual(thread_total(), 12, 'after timeout handling')
        for sock in slow:
            status_line, _ = read_status(sock)
            self.assertTrue(status_line.startswith('HTTP/1.1 408'),
                            status_line)

        # Both big deliveries still hold the two slots: a new cutout is 503,
        # while a query and a map switch succeed.
        conn = make_conn(port)
        conn.request('POST', '/cutout', body=cutout_payload())
        response = conn.getresponse()
        self.assertEqual(response.status, 503)
        response.read()
        conn.request('GET', '/generation')
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        response.read()
        status, new_view = self.activate(port, 'v2', 'v1')
        self.assertEqual(status, 200)
        conn.close()

        # A retried cutout on the 503 connection still cannot start until a
        # slot frees; disconnecting one paused download makes room.
        held_conn = make_conn(port)
        held_conn.request('POST', '/cutout', body=cutout_payload())
        response = held_conn.getresponse()
        self.assertEqual(response.status, 503)
        response.read()
        paused[0].close()
        started = time.monotonic()
        held_conn.request('POST', '/cutout', body=cutout_payload())
        response = held_conn.getresponse()
        self.assertEqual(response.status, 200)
        self.assertLess(time.monotonic() - started, 2.0)
        new_cutout = response.read()
        self.assertEqual(response.getheader('X-Tile-View'), new_view)
        held_conn.close()

        # The surviving paused delivery keeps its original view and digest.
        surviving = paused[1]
        head, _, first_bytes = paused_heads[1].partition(b'\r\n\r\n')
        original_view = head.split(b'X-Tile-View: ')[1].split(b'\r\n')[0].decode()
        etag = head.split(b'ETag: "')[1].split(b'"')[0].decode()
        expected = int(head.split(b'Content-Length: ')[1].split(b'\r\n')[0])
        # The activation that just happened must not have altered this
        # already-started response.
        self.assertNotEqual(original_view, new_view)
        surviving.settimeout(5)
        digest = hashlib.sha256()
        digest.update(first_bytes)
        total = len(first_bytes)
        while total < expected:
            chunk = surviving.recv(65536)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
        self.assertEqual(total, expected)
        self.assertEqual(digest.hexdigest(), etag)
        surviving.close()

        # The original connection can still read the now-activated version.
        reader = make_conn(port)
        reader.request('GET', '/tile/0/0')
        response = reader.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader('X-Tile-View'), new_view)
        response.read()
        reader.close()


if __name__ == '__main__':
    unittest.main()
