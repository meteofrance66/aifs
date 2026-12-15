#!/usr/bin/env python3
"""Grilles Europe AIFS (ECMWF, modèle IA, données ouvertes) pour les cartes des isobares du site.

Même format que les grilles Europe des pipelines CEP, GFS et ARPEGE, sur le cadre -45° à 41° de longitude, 28° à 61° N :

- ``pression`` : pression réduite au niveau de la mer (hPa), champ ``msl`` ;
- ``temperature`` : température à 2 m (°C), champ ``2t`` ;
- ``pluie_1h`` : pluie tombée depuis l'échéance précédente (mm), d'après le cumul ``tp``.

Échéances : toutes les 6 h jusqu'à +360 h (AIFS single, grille 0,25°, portail ECMWF open data, licence CC BY 4.0).

Format CEV1 (gzip) : en-tête ``<4sHHff`` (« CEV1 », largeur, hauteur, minimum, maximum), puis largeur × hauteur
entiers 16 bits petit-boutistes, ligne 0 au nord, lignes régulières en ordonnée Web Mercator, colonnes régulières en
longitude ; 65535 = valeur manquante. Valeur = minimum + q / 65534 × (maximum − minimum).
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import struct
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

from eccodes import codes_get, codes_get_values, codes_grib_new_from_file, codes_release
from ecmwf.opendata import Client

LOGGER = logging.getLogger("aifs.europe")
DEFAULT_CURRENT_INDEX_URL = "https://raw.githubusercontent.com/meteofrance66/aifs/data-europe/maps-europe/index.json"
OPEN_DATA_ROOT = "https://data.ecmwf.int/forecasts"
USER_AGENT = "alertes-meteo.com/aifs-europe/1.0.0"
MAX_HOURS = 360
LEADS = list(range(0, MAX_HOURS + 1, 6))

BOUNDS = {"south": 28.0, "west": -45.0, "north": 61.0, "east": 41.0}
STEP = 0.25
WIDTH = round((BOUNDS["east"] - BOUNDS["west"]) / STEP) + 1


def merc(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


Y_NORTH = float(merc(BOUNDS["north"]))
Y_SOUTH = float(merc(BOUNDS["south"]))
HEIGHT = round((Y_NORTH - Y_SOUTH) / math.radians(STEP)) + 1
ROW_LATS = np.degrees(2 * np.arctan(np.exp(np.linspace(Y_NORTH, Y_SOUTH, HEIGHT))) - np.pi / 2)
# Cadre en lignes sud → nord et colonnes ouest → est, pas de 0,25°.
TARGET_LATS = BOUNDS["south"] + STEP * np.arange(round((BOUNDS["north"] - BOUNDS["south"]) / STEP) + 1)
TARGET_LONS = BOUNDS["west"] + STEP * np.arange(WIDTH)


def iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_mercator(values: np.ndarray) -> np.ndarray:
    rows = (ROW_LATS - BOUNDS["south"]) / STEP
    r0 = np.clip(np.floor(rows).astype(int), 0, values.shape[0] - 2)
    weight = (rows - r0)[:, None]
    return values[r0] * (1 - weight) + values[r0 + 1] * weight


def write_probe(values: np.ndarray, destination: Path) -> None:
    grid = to_mercator(values).astype(np.float64)
    valid = np.isfinite(grid)
    minimum = float(np.nanmin(grid)) if valid.any() else 0.0
    maximum = float(np.nanmax(grid)) if valid.any() else 1.0
    if not maximum > minimum:
        maximum = minimum + 1.0
    encoded = np.full(grid.shape, 65535, dtype="<u2")
    encoded[valid] = np.rint((grid[valid] - minimum) / (maximum - minimum) * 65534.0).astype("<u2")
    destination.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sHHff", b"CEV1", grid.shape[1], grid.shape[0], minimum, maximum)
    with destination.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as compressed:
        compressed.write(header)
        compressed.write(encoded.tobytes(order="C"))




def write_index(output: Path, model: str, run_text: str, run: datetime, steps: list[dict]) -> None:
    index = {
        "model": model,
        "run_time": run_text,
        "generated_at": iso(datetime.now(timezone.utc)),
        "bounds": BOUNDS,
        "grid": {"width": WIDTH, "height": HEIGHT, "projection": "mercator"},
        "steps": steps,
    }
    root = output / "maps-europe"
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Run %s publié jusqu'à +%s h (%s échéances)", run_text, steps[-1]["lead_hour"], len(steps))


def write_steps(output: Path, run: datetime, fields: dict[int, dict[str, np.ndarray]]) -> list[dict]:
    steps = []
    for lead in sorted(fields):
        probes = {}
        for key, values in fields[lead].items():
            relative = f"maps-europe/values/{key}/{lead:03d}.hkv.gz"
            write_probe(values, output / relative)
            probes[key] = relative
        steps.append({"lead_hour": lead, "valid_time": iso(run + timedelta(hours=lead)), "probes": probes})
        LOGGER.info("+%s h : %s", lead, ", ".join(sorted(probes)))
    return steps


def published(url: str) -> tuple[str | None, int]:
    try:
        response = requests.get(url, timeout=(10, 30))
        if response.status_code != 200:
            return None, -1
        data = response.json()
        return data.get("run_time"), max((s["lead_hour"] for s in data.get("steps", [])), default=-1)
    except (requests.RequestException, ValueError):
        return None, -1


def crop(gid: int) -> np.ndarray:
    """Champ du message sur le cadre Europe (lignes sud → nord, colonnes ouest → est, pas 0,25°)."""
    ni, nj = codes_get(gid, "Ni"), codes_get(gid, "Nj")
    values = np.asarray(codes_get_values(gid), dtype=np.float64).reshape(nj, ni)
    missing = codes_get(gid, "missingValue")
    values = np.where((values == missing) | (np.abs(values) > 1e20), np.nan, values)
    lat_first = codes_get(gid, "latitudeOfFirstGridPointInDegrees")
    lat_last = codes_get(gid, "latitudeOfLastGridPointInDegrees")
    lon_first = codes_get(gid, "longitudeOfFirstGridPointInDegrees")
    step_lat = (lat_last - lat_first) / (nj - 1)
    step_lon = 360.0 / ni
    rows = np.rint((TARGET_LATS - lat_first) / step_lat).astype(int)
    columns = np.rint(((TARGET_LONS - lon_first) % 360.0) / step_lon).astype(int) % ni
    if rows.min() < 0 or rows.max() >= nj:
        raise RuntimeError(f"Latitudes hors de la grille AIFS ({lat_first} à {lat_last})")
    return values[np.ix_(rows, columns)]


def step_published(run: datetime, lead: int) -> bool:
    url = f"{OPEN_DATA_ROOT}/{run:%Y%m%d}/{run:%H}z/aifs-single/0p25/oper/{run:%Y%m%d%H}0000-{lead}h-oper-fc.index"
    response = requests.head(url, timeout=(10, 30), headers={"User-Agent": USER_AGENT}, allow_redirects=True)
    if response.status_code == 404:
        return False
    response.raise_for_status()
    return True


def select_run(client: Client) -> datetime:
    """Dernier run dont toutes les échéances (jusqu'à +360 h) sont publiées."""
    latest = client.latest(stream="oper", type="fc", step=MAX_HOURS, param="msl")
    for back in range(4):
        run = latest - timedelta(hours=6 * back)
        if step_published(run, MAX_HOURS):
            return run
    raise RuntimeError("Aucun run AIFS complet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--current-index-url", default=DEFAULT_CURRENT_INDEX_URL)
    parser.add_argument("--force", action="store_true", help="reconstruire même si le run est déjà publié")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    client = Client(source="ecmwf", model="aifs-single", resol="0p25", infer_stream_keyword=False)
    try:
        run = select_run(client)
    except RuntimeError as error:
        LOGGER.info("%s : publication précédente conservée", error)
        return
    run_text = iso(run)
    published_run, published_hours = published(args.current_index_url)
    if not args.force and published_run == run_text and published_hours >= MAX_HOURS:
        LOGGER.info("Run %s déjà publié : rien à faire", run_text)
        return
    fields: dict[int, dict[str, np.ndarray]] = {h: {} for h in LEADS}
    cumulative: dict[int, np.ndarray] = {}
    with tempfile.TemporaryDirectory() as work:
        for lead in LEADS:
            path = Path(work) / f"aifs_{lead:03d}.grib2"
            for attempt in range(1, 4):
                try:
                    client.retrieve(date=run.strftime("%Y%m%d"), time=run.hour, stream="oper", type="fc", step=lead, param=["msl", "2t", "tp"], target=str(path))
                    break
                except Exception as error:  # noqa: BLE001
                    LOGGER.warning("Échéance +%s h à retenter (%s/3) : %s", lead, attempt, error)
                    time.sleep(5 * attempt)
                    if attempt == 3:
                        raise
            with path.open("rb") as handle:
                while True:
                    gid = codes_grib_new_from_file(handle)
                    if gid is None:
                        break
                    try:
                        name = codes_get(gid, "shortName")
                        if name == "msl":
                            fields[lead]["pression"] = crop(gid) / 100.0
                        elif name == "2t":
                            fields[lead]["temperature"] = crop(gid) - 273.15
                        elif name == "tp":
                            cumulative[lead] = crop(gid) * 1000.0  # m -> mm
                    finally:
                        codes_release(gid)
            path.unlink(missing_ok=True)
            if "pression" not in fields[lead]:
                raise RuntimeError(f"Pression absente de l'échéance +{lead} h")
    for k, lead in enumerate(LEADS[1:], start=1):
        previous = LEADS[k - 1]
        if lead in cumulative and previous in cumulative:
            fields[lead]["pluie_1h"] = np.maximum(0.0, cumulative[lead] - cumulative[previous])
    steps = write_steps(args.output_dir, run, fields)
    write_index(args.output_dir, "AIFS (ECMWF)", run_text, run, steps)


if __name__ == "__main__":
    main()
