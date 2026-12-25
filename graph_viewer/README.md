# Knowledge graph visualizer

    python export_graph.py path/to/graph.db -o graph.json

Open `index.html` in a browser, then drop `graph.json` on it (or use the file picker).
`sample_graph.json` is a test graph. `python make_sample.py 4000 3500 big.json` makes a bigger one.

No server or build step, but internet is needed: Three.js and d3-force-3d come from cdn.jsdelivr.net.

Controls: left-drag orbits, wheel zooms, right-drag pans, click a node to select and fly to it.

From Python or JavaScript, call `window.loadGraph(data)` with the parsed JSON once the page has loaded.

Notes: degree counts every edge (parallel edges included); clusters include isolated nodes;
filters use full-graph degree; statistics describe the whole graph.
