"""Full operator drill: held candidate, held tile, rollback, rewritten packs."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import tracemalloc
import unittest

from scenario import write_pack
from tile_origin import server

BAD = b'P5\n2 1\n255\n\x00\x01'
HEALTHY_V2 = b'P5\n2 1\n255\n\x00\x02'
INITIAL_BAD = b'P5\n2 1\n255\n\x10\x11'
INITIAL_HEALTHY = b'P5\n2 1\n255\n\x10\x12'
CANDIDATE_BAD = b'P5\n2 1\n255\n\x20\x21'
CANDIDATE_HEALTHY = b'P5\n2 1\n255\n\x20\x22'


def etag(data):
    return '"' + hashlib.sha256(data).hexdigest() + '"'


def call(conn, path, method='GET'):
    conn.request(method, path)
    response = conn.getresponse()
    return (response.status, response.getheader('X-Tile-Generation'),
            response.getheader('X-Tile-View'), response.getheader('ETag'),
            response.read())


class DrillTests(unittest.TestCase):
    def run_drill(self):
        paused, release_candidate = Event(), Event()
        in_flight, release_tile = Event(), Event()
        armed = []

        def before_read(version):
            if version == 'cand' and armed:
                armed.pop()
                paused.set()
                if not release_candidate.wait(5):
                    raise TimeoutError('candidate read latch did not open')

        def before_tile(version, key):
            if version == 'v2' and key == '3/5':
                in_flight.set()
                if not release_tile.wait(5):
                    raise TimeoutError('tile latch did not open')

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_pack(root, 'v1', {'3/5': INITIAL_BAD, '4/5': INITIAL_HEALTHY})
            write_pack(root, 'v2', {'3/5': BAD, '4/5': HEALTHY_V2})
            write_pack(root, 'cand', {'3/5': CANDIDATE_BAD, '4/5': CANDIDATE_HEALTHY})
            armed.append(True)
            tracemalloc.start()
            answers = self.execute(root, before_read, before_tile,
                                   paused, release_candidate, in_flight, release_tile)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        return answers, peak

    def execute(self, root, before_read, before_tile, paused, release_candidate,
                in_flight, release_tile):
        answers = {}
        with server(root, 'v1', before_read=before_read, before_tile=before_tile) as http:
            thread = Thread(target=http.serve_forever, kwargs={'poll_interval': 0.02})
            thread.start()
            try:
                port = http.server_port
                operator = HTTPConnection('127.0.0.1', port, timeout=6)
                reader = HTTPConnection('127.0.0.1', port, timeout=6)
                candidate_conn = HTTPConnection('127.0.0.1', port, timeout=6)
                try:
                    answers['initial'] = call(operator, '/generation')
                    with ThreadPoolExecutor(2) as pool:
                        candidate = pool.submit(
                            call, candidate_conn,
                            '/activate?version=cand&expected=v1', 'POST')
                        self.assertTrue(paused.wait(3))
                        activated = call(operator, '/activate?version=v2&expected=v1', 'POST')
                        answers['activated'] = activated
                        held = pool.submit(call, reader, '/tile/3/5')
                        self.assertTrue(in_flight.wait(3))
                        # Source packs for both live versions are rewritten and then removed.
                        for version in ('v1', 'v2'):
                            (root / version / '3_5.pgm').unlink()
                            (root / version / '4_5.pgm').unlink()
                            (root / version / 'tiles.json').write_text('{}')
                        (root / 'v1').rename(root / 'moved-v1')
                        (root / 'v2').rename(root / 'moved-v2')
                        rolled = call(
                            operator, f'/rollback?expected={activated[2]}&tile=3%2F5', 'POST')
                        answers['rolled'] = rolled
                        release_tile.set()
                        answers['held'] = held.result(timeout=5)
                        answers['same_conn'] = call(reader, '/tile/3/5')
                        answers['withdrawn_healthy'] = call(
                            operator, '/tile/4/5?view=' + activated[2])
                        answers['withdrawn_reported'] = call(
                            operator, '/tile/3/5?view=' + activated[2])
                        answers['current'] = call(operator, '/tile/3/5')
                        release_candidate.set()
                        answers['candidate'] = candidate.result(timeout=5)
                        answers['reissued'] = call(
                            candidate_conn, '/activate?version=cand&expected=v1', 'POST')
                finally:
                    operator.close()
                    reader.close()
                    candidate_conn.close()
            finally:
                http.shutdown()
                thread.join(timeout=3)
        return answers

    def test_full_drill(self):
        answers, peak = self.run_drill()
        self.assertEqual(answers['initial'][:2], (200, None))
        self.assertEqual(answers['initial'][4], b'v1')
        activated = answers['activated']
        self.assertEqual(activated[:2], (200, None))
        self.assertNotEqual(activated[2], answers['initial'][2])
        rolled = answers['rolled']
        self.assertEqual(rolled[:2], (200, None))
        self.assertEqual(rolled[4], b'v1')
        self.assertNotEqual(rolled[2], activated[2])
        # The held tile still delivers its acquired v2 bytes, view and digest.
        held = answers['held']
        self.assertEqual((held[0], held[1], held[2], held[3]),
                         (200, 'v2', activated[2], etag(BAD)))
        self.assertEqual(held[4], BAD)
        # The same connection then reads the restored initial view.
        self.assertEqual(answers['same_conn'][:2], (200, 'v1'))
        self.assertEqual(answers['same_conn'][4], INITIAL_BAD)
        # Withdrawn view keeps healthy bytes and its original ETag.
        healthy = answers['withdrawn_healthy']
        self.assertEqual((healthy[0], healthy[1], healthy[2], healthy[3]),
                         (200, 'v2', activated[2], etag(HEALTHY_V2)))
        self.assertEqual(healthy[4], HEALTHY_V2)
        # The reported coordinate conflicts and names the current view.
        reported = answers['withdrawn_reported']
        self.assertEqual((reported[0], reported[2], reported[4]),
                         (409, rolled[2], b'view expired'))
        # Normal requests read the restored initial view.
        self.assertEqual(answers['current'][:2], (200, 'v1'))
        self.assertEqual(answers['current'][4], INITIAL_BAD)
        # The candidate admitted before the switch is refused without publishing.
        self.assertEqual(answers['candidate'][0], 409)
        # Re-issuing once the view has settled publishes the candidate.
        self.assertEqual(answers['reissued'][0], 200)
        self.assertEqual(answers['reissued'][4], b'cand')
        self.assertLess(peak, 14 * 1024 * 1024)


if __name__ == '__main__':
    unittest.main()
