from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest

from scenario import LATE, NEW, OLD, SHARED, call, client, served, service


class ViewTests(unittest.TestCase):
    def test_views_are_stable_and_rotate_on_every_switch(self):
        with service() as port, client(port) as reader:
            first = call(reader, '/generation')
            self.assertEqual((first[0], first[1], first[3]), (200, None, b'old'))
            self.assertRegex(first[2], r'^[A-Za-z0-9_-]{1,64}$')
            self.assertEqual(call(reader, '/tile/3/5'), (200, 'old', first[2], OLD))
            self.assertEqual(call(reader, '/generation')[2], first[2])
            activated = call(reader, '/activate?version=new&expected=old', 'POST')
            self.assertEqual((activated[0], activated[1], activated[3]), (200, None, b'new'))
            second = activated[2]
            self.assertNotEqual(second, first[2])
            self.assertEqual(call(reader, '/tile/3/5'), (200, 'new', second, NEW))

    def test_rollback_restores_bytes_after_directories_disappear(self):
        with served() as (root, port, _), client(port) as operator:
            activated = call(operator, '/activate?version=new&expected=old', 'POST')
            # Both source directories are rewritten and removed after delivery.
            (root / 'old' / '3_5.pgm').write_bytes(b'tampered')
            (root / 'new' / '3_5.pgm').write_bytes(b'tampered')
            (root / 'old' / 'tiles.json').write_text('{}')
            (root / 'new' / 'tiles.json').write_text('{}')
            rolled = call(operator, f'/rollback?expected={activated[2]}&tile=3%2F5', 'POST')
            self.assertEqual((rolled[0], rolled[1], rolled[3]), (200, None, b'old'))
            self.assertNotEqual(rolled[2], activated[2])
            self.assertEqual(call(operator, '/tile/3/5'), (200, 'old', rolled[2], OLD))

    def test_rollback_rejects_bad_parameters_stale_view_and_second_round(self):
        with service() as port, client(port) as operator:
            view = call(operator, '/generation')[2]
            for query in ('expected=bad!view&tile=3%2F5', 'expected=short&tile=bad',
                          'expected=short&tile=3_5', 'expected=short',
                          'expected=short&tile=3%2F5&extra=1'):
                self.assertEqual(call(operator, '/rollback?' + query, 'POST')[0], 422)
            # A validly shaped but unknown view conflicts rather than 422s.
            self.assertEqual(call(operator, '/rollback?expected=short&tile=3%2F5', 'POST')[0], 409)
            # Nothing to roll back before any activation.
            self.assertEqual(call(operator, f'/rollback?expected={view}&tile=3%2F5', 'POST')[0], 409)
            activated = call(operator, '/activate?version=new&expected=old', 'POST')
            self.assertEqual(call(operator, f'/rollback?expected={view}&tile=3%2F5', 'POST')[0], 409)
            rolled = call(operator, f'/rollback?expected={activated[2]}&tile=3%2F5', 'POST')
            self.assertEqual(rolled[0], 200)
            self.assertEqual(call(operator, '/tile/3/5'), (200, 'old', rolled[2], OLD))
            # A second rollback in the same round is refused without changing the view.
            self.assertEqual(call(operator, f'/rollback?expected={rolled[2]}&tile=3%2F5', 'POST')[0], 409)
            self.assertEqual(call(operator, '/generation')[2], rolled[2])

    def test_rollback_needs_reported_coordinate_in_current_view(self):
        with service() as port, client(port) as operator:
            view = call(operator, '/generation')[2]
            activated = call(operator, '/activate?version=new&expected=old', 'POST')
            missing = call(operator, f'/rollback?expected={activated[2]}&tile=9%2F9', 'POST')
            self.assertEqual(missing[:3], (422, None, None))
            self.assertEqual(call(operator, '/generation')[2], activated[2])
            self.assertEqual(call(operator, '/tile/3/5')[1], 'new')
            self.assertEqual(call(operator, f'/rollback?expected={view}&tile=3%2F5', 'POST')[0], 409)

    def test_withdrawn_view_serves_healthy_tiles_but_not_reported_one(self):
        with service() as port, client(port) as operator:
            initial = call(operator, '/generation')
            activated = call(operator, '/activate?version=new&expected=old', 'POST')
            bad = activated[2]
            rolled = call(operator, f'/rollback?expected={bad}&tile=3%2F5', 'POST')
            self.assertEqual(call(operator, f'/tile/4/5?view={bad}'), (200, 'new', bad, SHARED))
            conflict = call(operator, f'/tile/3/5?view={bad}')
            self.assertEqual(conflict[:3], (409, None, rolled[2]))
            unknown = call(operator, '/tile/3/5?view=nope')
            self.assertEqual(unknown[:3], (409, None, rolled[2]))
            self.assertEqual(unknown[3], b'view expired')
            # The view from before activation is no longer retained.
            self.assertEqual(call(operator, f'/tile/3/5?view={initial[2]}')[:3],
                             (409, None, rolled[2]))
            self.assertEqual(call(operator, '/tile/3/5?view=' + rolled[2]),
                             (200, 'old', rolled[2], OLD))

    def test_withdrawn_missing_tile_is_404(self):
        with service() as port, client(port) as operator:
            activated = call(operator, '/activate?version=new&expected=old', 'POST')
            rolled = call(operator, f'/rollback?expected={activated[2]}&tile=3%2F5', 'POST')
            self.assertEqual(call(operator, f'/tile/32/0?view={activated[2]}')[:3], (404, None, None))
            self.assertEqual(call(operator, f'/tile/32/0?view={rolled[2]}')[:3], (404, None, None))
            self.assertEqual(call(operator, '/tile/32/0?view=bogus')[:3], (409, None, rolled[2]))

    def test_uncommitted_candidate_read_is_overtaken(self):
        reading, release, armed = Event(), Event(), []

        def slow_read(version):
            if version == 'new' and armed:
                armed.pop()
                reading.set()
                if not release.wait(3):
                    raise TimeoutError('candidate read latch did not open')

        armed.append(True)
        with service(before_read=slow_read) as port, client(port) as pending_client:
            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(
                    call, pending_client, '/activate?version=new&expected=old', 'POST')
                self.assertTrue(reading.wait(2))
                # A different legal candidate read completes while the first is held.
                with client(port) as other:
                    self.assertEqual(
                        call(other, '/activate?version=late&expected=old', 'POST')[0], 200)
                    current = call(other, '/tile/3/5')
                    self.assertEqual((current[1], current[3]), ('late', LATE))
                release.set()
                overtaken = pending.result(timeout=3)
                self.assertEqual(overtaken[0], 409)
                self.assertEqual(call(pending_client, '/generation')[3], b'late')

    def test_rollback_completes_during_candidate_read(self):
        reading, release, armed = Event(), Event(), []

        def slow_read(version):
            if version == 'late' and armed:
                armed.pop()
                reading.set()
                if not release.wait(3):
                    raise TimeoutError('candidate read latch did not open')

        armed.append(True)
        with service(before_read=slow_read) as port, client(port) as pending_client:
            activated = call(pending_client, '/activate?version=new&expected=old', 'POST')
            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(
                    call, pending_client, '/activate?version=late&expected=new', 'POST')
                self.assertTrue(reading.wait(2))
                with client(port) as other:
                    rolled = call(
                        other, f'/rollback?expected={activated[2]}&tile=3%2F5', 'POST')
                    self.assertEqual((rolled[0], rolled[3]), (200, b'old'))
                release.set()
                stale = pending.result(timeout=3)
                self.assertEqual(stale[0], 409)
                self.assertEqual(call(pending_client, '/generation')[3], b'old')
            # The interrupted candidate may be re-issued once the view settles.
            self.assertEqual(
                call(pending_client, '/activate?version=late&expected=old', 'POST')[0], 200)

    def test_held_candidate_is_stale_even_when_name_matches_expected(self):
        reading, release, armed = Event(), Event(), []

        def slow_read(version):
            if version == 'new' and armed:
                armed.pop()
                reading.set()
                if not release.wait(3):
                    raise TimeoutError('candidate read latch did not open')

        armed.append(True)
        with service(before_read=slow_read) as port, client(port) as pending_client:
            with ThreadPoolExecutor(1) as pool:
                self.assertEqual(call(pending_client, '/generation')[3], b'old')
                pending = pool.submit(
                    call, pending_client, '/activate?version=new&expected=old', 'POST')
                self.assertTrue(reading.wait(2))
                with client(port) as other:
                    self.assertEqual(
                        call(other, '/activate?version=new&expected=old', 'POST')[0], 200)
                release.set()
                stale = pending.result(timeout=3)
                self.assertEqual(stale[0], 409)
                self.assertEqual(call(pending_client, '/generation')[3], b'new')
            # Re-issuing from the now-current view publishes normally.
            self.assertEqual(
                call(pending_client, '/activate?version=new&expected=new', 'POST')[0], 200)


if __name__ == '__main__':
    unittest.main()
