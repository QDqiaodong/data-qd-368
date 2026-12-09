# Live map tile origin

A map service keeps a complete immutable tile pack in memory. `GET /tile/<x>/<y>` serves the original grayscale tile bytes, the pack generation and its digest. `POST /activate?version=west-2&expected=west-1` loads a candidate after checking the current version, verifies every tile against its manifest, and swaps the published generation. An earlier request keeps its acquired pack. `GET /generation` identifies the active pack. A checksum failure returns HTTP 422, a stale precondition returns 409, and a missing tile returns 404.

Serve with `python3 -B tile_origin.py PACK_ROOT INITIAL_VERSION` on localhost. Pack directories contain `tiles.json` mapping `x/y` to SHA-256 plus corresponding `x_y.pgm` files. Treat the pack root as local operator input. Each candidate is limited to 256 tiles, 256 KiB per tile and 8 MiB total. The route resets to the specified initial generation on process restart. Requests admitted before activation keep the old immutable pack. One map request pins one generation.

Python 3.11 standard library. The synthetic fixture uses two-pixel PGM files and two real HTTP clients.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```

A broken candidate is refused. The original TCP connection receives old bytes `1227` for a held request and new bytes `1251` for its next request.
