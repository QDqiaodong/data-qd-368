from concurrent.futures import ThreadPoolExecutor
from threading import Event

from scenario import NEW, OLD, client, exchange, service

admitted, release = Event(), Event()


def hold(version, _):
    if version == 'old':
        admitted.set()
        if not release.wait(3):
            raise TimeoutError('request remained blocked')


with service(hold) as port, client(port) as reader, client(port) as operator, ThreadPoolExecutor(1) as task:
    assert exchange(reader, '/generation') == (200, None, b'old')
    socket = reader.sock
    pending = task.submit(exchange, reader, '/tile/3/5')
    try:
        assert admitted.wait(2)
        failure = exchange(operator, '/activate?version=broken&expected=old', 'POST')
        assert failure == (422, None, b'checksum mismatch for tile 3/5')
        print(f'Candidate rejected with HTTP {failure[0]}: {failure[2].decode()}')
        assert exchange(operator, '/activate?version=new&expected=old', 'POST')[0] == 200
    finally:
        release.set()
    old = pending.result(timeout=2)
    new = exchange(reader, '/tile/3/5')
    assert (old, new) == ((200, 'old', OLD), (200, 'new', NEW)) and reader.sock is socket
    print(f'Original TCP connection received {old[1]} {old[2][-2:].hex()}, then {new[1]} {new[2][-2:].hex()}')
