from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest

from scenario import NEW, OLD, client, exchange, service


class OriginTests(unittest.TestCase):
    def test_old_request_and_socket_survive_activation(self):
        admitted, release = Event(), Event()

        def hold(version, key):
            if version == 'old' and key == '3/5':
                admitted.set()
                if not release.wait(3):
                    raise TimeoutError('request latch did not open')

        with service(hold) as port, client(port) as reader, client(port) as operator, ThreadPoolExecutor(1) as pool:
            self.assertEqual(exchange(reader, '/generation'), (200, None, b'old'))
            socket = reader.sock
            future = pool.submit(exchange, reader, '/tile/3/5')
            try:
                self.assertTrue(admitted.wait(2))
                self.assertEqual(exchange(operator, '/activate?version=new&expected=old', 'POST')[0], 200)
                self.assertEqual(exchange(operator, '/tile/3/5'), (200, 'new', NEW))
            finally:
                release.set()
            self.assertEqual(future.result(timeout=2), (200, 'old', OLD))
            self.assertEqual(exchange(reader, '/tile/3/5'), (200, 'new', NEW))
            self.assertIs(reader.sock, socket)

    def test_corrupt_package_and_compare_precondition(self):
        with service() as port, client(port) as reader:
            failure = exchange(reader, '/activate?version=broken&expected=old', 'POST')
            self.assertEqual(failure, (422, None, b'checksum mismatch for tile 3/5'))
            self.assertEqual(exchange(reader, '/tile/3/5'), (200, 'old', OLD))
            self.assertEqual(exchange(reader, '/activate?version=new&expected=new', 'POST')[0], 409)
            self.assertEqual(exchange(reader, '/tile/3/5'), (200, 'old', OLD))

    def test_missing_tile_is_distinct_from_other_responses(self):
        with service() as port, client(port) as reader:
            self.assertEqual(exchange(reader, '/tile/32/0'), (404, None, b'tile missing'))
            self.assertEqual(exchange(reader, '/generation'), (200, None, b'old'))
