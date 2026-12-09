"""Memory budget for small cartographic revisions."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import tracemalloc
import unittest

from scenario import call, client, write_pack
from tile_origin import server

TILE = 256 * 1024
KEYS = [f'{x}/{y}' for x in range(4) for y in range(8)]  # 32 x 256 KiB = 8 MiB


def payload(seed, index):
    block = hashlib.sha256(f'{seed}:{index}'.encode()).digest()
    return bytes(block[i % 32] for i in range(TILE))


def revision(seed):
    return {key: payload(seed, i) for i, key in enumerate(KEYS)}


def revised(base, key, seed):
    return {**base, key: payload(seed, 99)}


class MemoryTests(unittest.TestCase):
    def test_initial_activate_rollback_reactivate_fits_fourteen_mib(self):
        paused, release, armed = Event(), Event(), []

        def before_read(version):
            if version == 'cand' and armed:
                armed.pop()
                paused.set()
                if not release.wait(5):
                    raise TimeoutError('candidate read latch did not open')

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            initial = revision('base')
            first = revised(initial, KEYS[0], 'first')
            candidate = revised(initial, KEYS[1], 'cand')
            write_pack(root, 'v1', initial)
            write_pack(root, 'v2', first)
            write_pack(root, 'cand', candidate)
            del initial, first, candidate

            armed.append(True)
            tracemalloc.start()
            answers = self.drive(root, before_read, paused, release)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()

        self.assertEqual(answers[0][3], b'v1')
        self.assertEqual(answers[1][3], b'v2')
        self.assertEqual(answers[2][3], b'v1')
        # Held tile and final tile both carry the second revision's bytes.
        self.assertEqual(answers[3][1], 'v1')
        self.assertEqual(answers[5][1], 'cand')
        self.assertLess(peak, 14 * 1024 * 1024)

    def drive(self, root, before_read, paused, release):
        answers = []
        with server(root, 'v1', before_read=before_read) as http:
            thread = Thread(target=http.serve_forever, kwargs={'poll_interval': 0.02})
            thread.start()
            try:
                with client(http.server_port) as operator, client(http.server_port) as reader:
                    answers.append(call(operator, '/generation'))
                    activated = call(operator, '/activate?version=v2&expected=v1', 'POST')
                    answers.append(activated)
                    key = KEYS[0].replace('/', '%2F')
                    answers.append(call(
                        operator, f'/rollback?expected={activated[2]}&tile={key}', 'POST'))
                    with ThreadPoolExecutor(1) as pool:
                        pending = pool.submit(
                            call, reader, '/activate?version=cand&expected=v1', 'POST')
                        if not paused.wait(5):
                            raise TimeoutError('candidate read latch did not open')
                        # A tile response is in flight while the candidate is paused.
                        answers.append(call(operator, f'/tile/{KEYS[2]}'))
                        release.set()
                        answers.append(pending.result(timeout=5))
                        answers.append(call(operator, f'/tile/{KEYS[1]}'))
            finally:
                http.shutdown()
                thread.join(timeout=3)
        return answers


if __name__ == '__main__':
    unittest.main()
