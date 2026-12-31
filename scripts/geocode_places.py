"""Look up the towns shown on the maps in OpenStreetMap (Nominatim) and save them to a CSV.

Mehar is left out: OpenStreetMap has no town point for it under that name, only the
sub-district boundary. Run once; the CSV is kept in the repo so the maps do not depend on a
live service. Nominatim's usage policy allows at most one request per second.
Map data © OpenStreetMap contributors, ODbL.

Usage:
    uv run python -I scripts/geocode_places.py
"""

from __future__ import annotations

import csv
import json
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

PLACES = [  # (label, structured query)
    ("Larkana", {"city": "Larkana"}),
    ("Dadu", {"city": "Dadu"}),
    ("Johi", {"city": "Johi"}),
    ("Khairpur Nathan Shah", {"city": "Khairpur Nathan Shah"}),
    ("Sehwan", {"city": "Sehwan"}),
    ("Jacobabad", {"city": "Jacobabad"}),
    ("Shikarpur", {"city": "Shikarpur"}),
    ("Sukkur", {"city": "Sukkur"}),
    ("Hyderabad", {"city": "Hyderabad"}),
    ("Karachi", {"city": "Karachi"}),
    ("Manchar Lake", {"q": "Manchar Lake, Sindh, Pakistan"}),
]
URL = "https://nominatim.openstreetmap.org/search"


def main() -> None:
    out = Path("configs/places_sindh.csv")
    rows = []
    for label, query in PLACES:
        params = {**query, "format": "json", "limit": "1"}
        if "q" not in query:
            params.update(state="Sindh", country="Pakistan")
        req = urllib.request.Request(
            URL + "?" + urllib.parse.urlencode(params),
            headers={"User-Agent": "sar-flood-mapping-research/0.1"},
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            hits = json.load(response)
        if not hits:
            raise SystemExit(f"no result for {label}")
        hit = hits[0]
        rows.append(
            {
                "name": label,
                "lat": round(float(hit["lat"]), 5),
                "lon": round(float(hit["lon"]), 5),
                "osm_type": hit.get("osm_type"),
                "osm_id": hit.get("osm_id"),
                "osm_class": f"{hit.get('class')}/{hit.get('type')}",
            }
        )
        print(rows[-1])
        time.sleep(1.1)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        fh.write(
            f"# Town locations from OpenStreetMap Nominatim, {date.today().isoformat()}. "
            "© OpenStreetMap contributors, ODbL. Made by scripts/geocode_places.py\n"
        )
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
