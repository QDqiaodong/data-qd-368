# Live map tile origin

A map service keeps complete immutable tile packs in memory. `POST /activate?version=west-2&expected=west-1` loads a candidate after checking the current version, verifies every tile against its manifest, and swaps the published generation. An earlier request keeps its acquired pack. `GET /generation` returns the active version name. `GET /tile/<x>/<y>` serves the original grayscale tile bytes, the pack generation, its digest and its view identifier. A checksum failure returns HTTP 422, a stale precondition returns 409, and a missing tile returns 404.

Every successful activation or rollback publishes a fresh view identifier in `X-Tile-View`, also on `/generation` and successful tile responses. An identifier is 1–64 characters of ASCII letters, digits, hyphen or underscore. It stays stable between switches, and rotating it even when the version name repeats lets a client tell two publications apart. A tile request admitted before a switch is delivered under the view it acquired, with that view's identifier.

`GET /tile/<x>/<y>?view=VIEW` re-reads tiles under a previous view so a mosaic already under construction can continue. The current view follows the ordinary rules. The view just withdrawn by a rollback stays readable for healthy coordinates, with its original bytes, generation name and identifier, until the next successful activation; its missing tiles are still 404. Asking for the reported coordinate, a view older than the withdrawn one, or an unknown view returns 409 with the current `X-Tile-View` in the response header, so the client can restart.

`POST /rollback?expected=VIEW&tile=X%2FY` (empty body) rolls back one successful activation. The operator supplies the current view identifier and a published coordinate that was manually confirmed to be drawn wrong; the service restores the pack published before that activation and replies 200 with the restored version name and the new `X-Tile-View`. The restore is served from the bytes that were verified and delivered at activation time, so the source directory may have been rewritten or moved in between. Malformed parameters return 422; valid parameters with a stale view or nothing to roll back return 409; a valid rollback whose current view lacks the reported coordinate returns 422. A failure never changes the view. Only one rollback succeeds per activation round, and a restart serves the specified initial generation again.

Source packs are read outside the publication lock, so other legal activations and rollbacks complete while a candidate read is still running. A candidate whose read began before a successful switch and has not committed yet is refused with 409 when it finishes, even if the version name has returned to the request's `expected`; it can be activated again afterwards.

Serve with `python3 -B tile_origin.py PACK_ROOT INITIAL_VERSION` on localhost. Pack directories contain `tiles.json` mapping `x/y` to SHA-256 plus corresponding `x_y.pgm` files. Treat the pack root as local operator input. Each candidate is limited to 256 tiles, 256 KiB per tile and 8 MiB total. The route resets to the specified initial generation on process restart.

Verified tile bytes are shared across live generations by digest, which keeps small cartographic revisions within a separate memory budget. A revision changing at most two coordinates of an 8 MiB pack adds only those bytes, so a run through initial load, activation, rollback and re-activation of a candidate stays under 14 MiB of traced Python allocations. Packs within the original size limits still work normally.

Python 3.11 standard library. The synthetic fixture uses two-pixel PGM files and real HTTP clients.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```

A broken candidate is refused. The original TCP connection receives old bytes `1227` for a held request and new bytes `1251` for its next request.
