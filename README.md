# coffee-3d

Bay Area coffee shops as tiny dioramas in coffee cups: <https://davidheineman.github.io/coffee-3d/>

Each cup holds the café's real building and surroundings, built from OpenStreetMap footprints,
USGS 3DEP LiDAR (roofs via Roofer, trees from the canopy height model) and USDA NAIP aerial imagery,
with Claude filling in building styles. `viewer/themes.js` adds town-specific art direction.

- `viewer/table2.html` – the café table (click a mug, or use the arrow keys)
- `viewer/table.html` – Stanford buildings table
- `viewer/cup.html` – a single cup
- `viewer/city.html` – the full city-scene viewer

Rebuild a scene:

```bash
pip install -r requirements.txt
python latlon2mesh.py --lat 37.4632329 --lon -122.4294914 --radius 80 --out viewer/cafes/cafe-society
```
