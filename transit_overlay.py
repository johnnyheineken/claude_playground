#!/usr/bin/env python3
"""
Transit network overlay visualization.
Overlays subway + tram networks of multiple cities at 1:1 scale.
Data source: OpenStreetMap via Overpass API.
"""

import json
import math
import os
import time
import pickle
from pathlib import Path

import requests
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

CACHE_DIR = Path("transit_cache")
CACHE_DIR.mkdir(exist_ok=True)
OUTPUT_DIR = Path("transit_overlays")
OUTPUT_DIR.mkdir(exist_ok=True)

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

CITIES = {
    # include_rail pulls route=train + route=light_rail — Esko for Prague,
    # Elizabeth line / Overground / Thameslink / DLR for London. Enabled for
    # both so the size comparison stays like-for-like; leaving it on for only
    # one city would silently change what "the network" means between them.
    "Prague":   {"lat": 50.0755, "lon": 14.4378, "country": "Czech Republic",  "color": "#CC0000", "radius_km": 28, "include_rail": True},
    "London":   {"lat": 51.5074, "lon": -0.1278,  "country": "United Kingdom",   "color": "#003087", "radius_km": 50, "include_rail": True},
    "Athens":   {"lat": 37.9838, "lon": 23.7275,  "country": "Greece",           "color": "#1B6CA8", "radius_km": 28},
    "Vienna":   {"lat": 48.2082, "lon": 16.3738,  "country": "Austria",          "color": "#C55A11", "radius_km": 28},
    "Budapest": {"lat": 47.4979, "lon": 19.0402,  "country": "Hungary",          "color": "#7B1FA2", "radius_km": 28},
    "Berlin":   {"lat": 52.5200, "lon": 13.4050,  "country": "Germany",          "color": "#00796B", "radius_km": 35},
    "Munich":   {"lat": 48.1351, "lon": 11.5820,  "country": "Germany",          "color": "#2E7D32", "radius_km": 28},
}

BG_COLOR = "#F5F0E8"
BOUNDARY_COLOR = "#2C2C2C"
HOST_TRANSIT_COLOR = "#8A8A8A"


# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------

def to_meters(lat, lon, clat, clon):
    """Convert lat/lon to local meters relative to (clat, clon)."""
    lat_rad = math.radians(clat)
    dx = (lon - clon) * math.cos(lat_rad) * 111319.9
    dy = (lat - clat) * 111319.9
    return dx, dy


# ---------------------------------------------------------------------------
# Data fetching (with disk cache)
# ---------------------------------------------------------------------------

HEADERS = {"User-Agent": "TransitOverlayViz/1.0 (educational; contact janhynek@gmail.com)"}


def _overpass_query(query, cache_path):
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    print(f"    Querying Overpass…")
    delays = [10, 20, 40, 80]
    for attempt, delay in enumerate(delays):
        try:
            resp = requests.get(OVERPASS_URL, params={"data": query},
                                headers=HEADERS, timeout=240)
            if resp.status_code == 429:
                wait = delay * 2
                print(f"    Rate limited. Waiting {wait}s…")
                time.sleep(wait)
                continue
            if resp.status_code in (502, 504):
                print(f"    Server timeout ({resp.status_code}). Waiting {delay}s…")
                time.sleep(delay)
                continue
            resp.raise_for_status()
            data = resp.json()
            with open(cache_path, "wb") as f:
                pickle.dump(data, f)
            time.sleep(5)
            return data
        except Exception as exc:
            print(f"    Attempt {attempt+1} error: {exc}")
            if attempt < len(delays) - 1:
                time.sleep(delay)
    print("    All retries failed. Returning empty.")
    return {"elements": []}


CLIP_RADIUS_M = 38_000  # matches the plotted view; keeps Eurostar etc. from
                        # dragging a straight line off to Paris


def clip_to_radius(pts, radius_m=CLIP_RADIUS_M):
    """Split a polyline into the runs of it that lie within radius_m of centre.

    Overpass `out geom` returns each relation's ENTIRE geometry, so a London
    National Rail query hands back services running to Birmingham and beyond.
    Without this the map grows long meaningless spokes to the frame edge.
    """
    runs, cur = [], []
    for x, y in pts:
        if math.hypot(x, y) <= radius_m:
            cur.append((x, y))
        elif cur:
            if len(cur) > 1:
                runs.append(cur)
            cur = []
    if len(cur) > 1:
        runs.append(cur)
    return runs


def fetch_rail(city, clat, clon, radius_km):
    """Heavy/light rail (route=train, route=light_rail), clipped to the view."""
    cache = CACHE_DIR / f"{city.lower()}_rail.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)

    dlat = radius_km / 111.0
    dlon = radius_km / (111.0 * math.cos(math.radians(clat)))
    bb = f"{clat-dlat},{clon-dlon},{clat+dlat},{clon+dlon}"
    query = f"""
[out:json][timeout:180];
(
  relation[route=train]({bb});
  relation[route=light_rail]({bb});
);
out geom;
"""
    raw = _overpass_query(query, CACHE_DIR / f"{city.lower()}_rail_raw.pkl")

    segs, seen = [], set()
    for el in raw.get("elements", []):
        if el["type"] != "relation":
            continue
        for mb in el.get("members", []):
            if mb["type"] != "way":
                continue
            if mb.get("role", "") in ("platform", "stop", "stop_exit_only", "stop_entry_only"):
                continue
            wid = mb.get("ref")
            if wid in seen:
                continue
            geom = mb.get("geometry", [])
            if len(geom) < 2:
                continue
            seen.add(wid)
            pts = [to_meters(n["lat"], n["lon"], clat, clon) for n in geom]
            segs.extend(clip_to_radius(pts))

    print(f"    {city}: {len(segs)} rail segments (clipped to {CLIP_RADIUS_M/1000:.0f} km)")
    with open(cache, "wb") as f:
        pickle.dump(segs, f)
    return segs


def fetch_routes(city, clat, clon, radius_km):
    """Return {"subway": [[(x,y)…]…], "tram": [[(x,y)…]…]} in local metres."""
    cache = CACHE_DIR / f"{city.lower()}_routes.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)

    dlat = radius_km / 111.0
    dlon = radius_km / (111.0 * math.cos(math.radians(clat)))
    bb = f"{clat-dlat},{clon-dlon},{clat+dlat},{clon+dlon}"
    query = f"""
[out:json][timeout:120];
(
  relation[route=subway]({bb});
  relation[route=metro]({bb});
  relation[route=tram]({bb});
);
out geom;
"""
    raw = _overpass_query(query, CACHE_DIR / f"{city.lower()}_raw.pkl")

    lines = {"subway": [], "tram": []}
    seen = set()
    for el in raw.get("elements", []):
        if el["type"] != "relation":
            continue
        rtype = el.get("tags", {}).get("route", "")
        if rtype == "metro":
            rtype = "subway"
        if rtype not in lines:
            continue
        for mb in el.get("members", []):
            if mb["type"] != "way":
                continue
            if mb.get("role", "") in ("platform", "stop", "stop_exit_only", "stop_entry_only"):
                continue
            wid = mb.get("ref")
            if wid in seen:
                continue
            geom = mb.get("geometry", [])
            if len(geom) < 2:
                continue
            seen.add(wid)
            pts = [to_meters(n["lat"], n["lon"], clat, clon) for n in geom]
            lines[rtype].append(pts)

    print(f"    {city}: {len(lines['subway'])} subway segments, {len(lines['tram'])} tram segments")
    with open(cache, "wb") as f:
        pickle.dump(lines, f)
    return lines


def fetch_boundary(city, country, clat, clon):
    """Return list of (x,y) metre coords for city boundary polygon."""
    cache = CACHE_DIR / f"{city.lower()}_boundary.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)

    import osmnx as ox
    print(f"    Fetching boundary for {city}…")
    # Try multiple queries for robustness
    queries = [
        f"{city}, {country}",
        city,
        f"City of {city}, {country}",
    ]
    try:
        geom = None
        for q in queries:
            try:
                gdf = ox.geocode_to_gdf(q)
                candidate = gdf.geometry.iloc[0]
                if candidate.geom_type in ("Polygon", "MultiPolygon"):
                    geom = candidate
                    break
            except Exception:
                continue
        if geom is None:
            raise ValueError(f"No polygon found for {city}")
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
        rings = [list(geom.exterior.coords)]
        for interior in geom.interiors:
            rings.append(list(interior.coords))
        result = [
            [to_meters(lat, lon, clat, clon) for lon, lat in ring]
            for ring in rings
        ]
    except Exception as exc:
        print(f"    Boundary error for {city}: {exc}")
        result = []
    with open(cache, "wb") as f:
        pickle.dump(result, f)
    time.sleep(1)
    return result


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def draw_routes(ax, routes, color, subway_lw=1.5, tram_lw=0.75, alpha=0.9, zorder=5):
    """Host and overlay MUST share line weights, else the heavier-drawn network
    reads as larger regardless of its true extent."""
    for pts in routes.get("subway", []):
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                color=color, lw=subway_lw, alpha=alpha, zorder=zorder, solid_capstyle="round")
    for pts in routes.get("tram", []):
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                color=color, lw=tram_lw, alpha=alpha, zorder=zorder, solid_capstyle="round")


def draw_rail(ax, segs, color, lw=0.45, alpha=0.3, zorder=3.5):
    """Suburban/heavy rail: thinner and fainter than metro so it reads as
    context rather than competing with the rapid-transit network. Kept well
    faded — there are ~10k London rail segments vs ~2.4k metro/tram ones, so
    at equal weight the suburban web would swamp the network being compared."""
    for pts in segs:
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                color=color, lw=lw, alpha=alpha, zorder=zorder, solid_capstyle="round")


def draw_rings(ax, radii_km=(5, 10, 20, 30), label=True, fontsize=6.5):
    for r in radii_km:
        ax.add_patch(plt.Circle((0, 0), r * 1000, fill=False, color="#9A9086",
                                lw=0.6, ls=(0, (3, 4)), alpha=0.75, zorder=2))
        if label:
            ax.text(0, r * 1000 + 500, f"{r} km", ha="center", va="bottom",
                    fontsize=fontsize, color="#8A8078", alpha=0.9, zorder=2)



def draw_boundary(ax, rings, color=BOUNDARY_COLOR, lw=1.5, fill_color="#E8E0D0", fill_alpha=0.3, zorder=3):
    if not rings:
        return
    outer = rings[0]
    bx = [p[0] for p in outer]
    by = [p[1] for p in outer]
    ax.fill(bx, by, color=fill_color, alpha=fill_alpha, zorder=zorder - 1)
    for ring in rings:
        ax.plot([p[0] for p in ring], [p[1] for p in ring],
                color=color, lw=lw, zorder=zorder)


def add_scale_bar(ax, view_m):
    x0 = -view_m * 0.87
    y0 = -view_m * 0.91
    ax.plot([x0, x0 + 10_000], [y0, y0], color="#333333", lw=2, zorder=10)
    ax.plot([x0, x0], [y0 - 400, y0 + 400], color="#333333", lw=1.5, zorder=10)
    ax.plot([x0 + 10_000, x0 + 10_000], [y0 - 400, y0 + 400], color="#333333", lw=1.5, zorder=10)
    ax.text(x0 + 5_000, y0 - 900, "10 km",
            ha="center", va="top", fontsize=7, color="#333333", zorder=10)


# ---------------------------------------------------------------------------
# Single-panel overlay
# ---------------------------------------------------------------------------

def plot_single(host_city, overlay_city, path):
    host = CITIES[host_city]
    overlay = CITIES[overlay_city]
    view_m = 38_000

    print(f"  → {overlay_city} on {host_city}")

    fig, ax = plt.subplots(figsize=(11, 9))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    # host boundary
    hbnd = fetch_boundary(host_city, host["country"], host["lat"], host["lon"])
    draw_boundary(ax, hbnd)

    draw_rings(ax)

    # host transit — same line weights as overlay, only colour differs
    if host.get("include_rail"):
        draw_rail(ax, fetch_rail(host_city, host["lat"], host["lon"], host["radius_km"]),
                  HOST_TRANSIT_COLOR, zorder=3.5)
    hroutes = fetch_routes(host_city, host["lat"], host["lon"], host["radius_km"])
    draw_routes(ax, hroutes, HOST_TRANSIT_COLOR, alpha=0.85, zorder=4)

    # overlay transit
    if overlay.get("include_rail"):
        draw_rail(ax, fetch_rail(overlay_city, overlay["lat"], overlay["lon"], overlay["radius_km"]),
                  overlay["color"], zorder=4.5)
    oroutes = fetch_routes(overlay_city, overlay["lat"], overlay["lon"], overlay["radius_km"])
    draw_routes(ax, oroutes, overlay["color"], alpha=0.85, zorder=5)

    ax.set_xlim(-view_m, view_m)
    ax.set_ylim(-view_m, view_m)
    ax.set_aspect("equal")
    ax.axis("off")

    add_scale_bar(ax, view_m)

    ax.set_title(
        f"{overlay_city}'s transit network overlaid on {host_city}  ·  1:1 scale",
        fontsize=13, fontweight="bold", color="#1A1A1A", pad=14
    )

    legend_elements = [
        Line2D([0], [0], color=overlay["color"], lw=2.5,
               label=f"{overlay_city} (subway + tram)"),
    ]
    if overlay.get("include_rail"):
        legend_elements.append(Line2D([0], [0], color=overlay["color"], lw=0.8, alpha=0.4,
                                      label=f"{overlay_city} suburban rail"))
    legend_elements.append(Line2D([0], [0], color=HOST_TRANSIT_COLOR, lw=1.5,
                                  label=f"{host_city} (subway + tram)"))
    if host.get("include_rail"):
        legend_elements.append(Line2D([0], [0], color=HOST_TRANSIT_COLOR, lw=0.8, alpha=0.4,
                                      label=f"{host_city} suburban rail"))
    legend_elements.append(Line2D([0], [0], color=BOUNDARY_COLOR, lw=1.5,
                                  label=f"{host_city} boundary"))
    ax.legend(handles=legend_elements, loc="lower right", fontsize=8,
              framealpha=0.85, facecolor=BG_COLOR, edgecolor="#AAAAAA")

    ax.text(0.01, 0.01, "Data: © OpenStreetMap contributors", transform=ax.transAxes,
            fontsize=6, color="#888888", va="bottom")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()


# ---------------------------------------------------------------------------
# Grid of multiple overlays
# ---------------------------------------------------------------------------

def plot_grid(pairs, title, path, view_m=38_000):
    n = len(pairs)
    cols = 3
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 7, rows * 6))
    fig.patch.set_facecolor(BG_COLOR)

    axf = axes.flatten() if n > 1 else [axes]

    for idx, (host_city, overlay_city) in enumerate(pairs):
        ax = axf[idx]
        ax.set_facecolor(BG_COLOR)
        host = CITIES[host_city]
        overlay = CITIES[overlay_city]

        hbnd = fetch_boundary(host_city, host["country"], host["lat"], host["lon"])
        draw_boundary(ax, hbnd, lw=1.0)

        draw_rings(ax, label=(idx == 0))

        hroutes = fetch_routes(host_city, host["lat"], host["lon"], host["radius_km"])
        draw_routes(ax, hroutes, HOST_TRANSIT_COLOR,
                    subway_lw=1.2, tram_lw=0.6, alpha=0.8, zorder=4)

        oroutes = fetch_routes(overlay_city, overlay["lat"], overlay["lon"], overlay["radius_km"])
        draw_routes(ax, oroutes, overlay["color"],
                    subway_lw=1.2, tram_lw=0.6, alpha=0.8, zorder=5)

        ax.set_xlim(-view_m, view_m)
        ax.set_ylim(-view_m, view_m)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{overlay_city}  on  {host_city}", fontsize=11,
                     fontweight="bold", color="#1A1A1A", pad=6)

        # tiny scale bar
        x0, y0 = -view_m * 0.87, -view_m * 0.91
        ax.plot([x0, x0 + 10_000], [y0, y0], color="#555", lw=1.5, zorder=10)
        ax.text(x0 + 5_000, y0 - 900, "10 km", ha="center", va="top",
                fontsize=6, color="#555", zorder=10)

    for idx in range(n, len(axf)):
        axf[idx].set_visible(False)

    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.01, color="#1A1A1A")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"  Grid saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def verify_scale():
    """Assert the local projection preserves true ground distance, then report
    each network's real extent so the maps can be checked against known values."""
    def haversine(la1, lo1, la2, lo2):
        R = 6371008.8
        p1, p2 = math.radians(la1), math.radians(la2)
        a = (math.sin((p2 - p1) / 2) ** 2
             + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2)
        return 2 * R * math.asin(math.sqrt(a))

    print("Projection check (local equirectangular vs. haversine):")
    worst = 0.0
    for name, c in CITIES.items():
        for dx_deg, dy_deg in ((0.30, 0.0), (0.0, 0.30), (0.25, 0.25)):
            la2, lo2 = c["lat"] + dy_deg, c["lon"] + dx_deg
            px, py = to_meters(la2, lo2, c["lat"], c["lon"])
            proj = math.hypot(px, py)
            true = haversine(c["lat"], c["lon"], la2, lo2)
            worst = max(worst, abs(proj - true) / true)
    print(f"  max error across all cities/offsets: {worst*100:.2f}%")
    assert worst < 0.01, "projection error exceeds 1% — maps would be misleading"

    print("\nMeasured network extents (km, E-W x N-S):")
    print(f"  {'city':10} {'boundary':>14} {'subway':>14} {'tram':>14}")
    for name, c in CITIES.items():
        routes = fetch_routes(name, c["lat"], c["lon"], c["radius_km"])
        bnd = fetch_boundary(name, c["country"], c["lat"], c["lon"])

        def ext(lists):
            xs = [p[0] for l in lists for p in l]
            ys = [p[1] for l in lists for p in l]
            if not xs:
                return "     —      "
            return f"{(max(xs)-min(xs))/1000:5.1f} x {(max(ys)-min(ys))/1000:5.1f}"

        print(f"  {name:10} {ext(bnd) if bnd else '     —      ':>14} "
              f"{ext(routes['subway']):>14} {ext(routes['tram']):>14}")
    print()


def main():
    verify_scale()

    others = ["London", "Athens", "Vienna", "Budapest", "Berlin", "Munich"]

    prague_on_others = [("London", "Prague"), ("Athens", "Prague"), ("Vienna", "Prague"),
                        ("Budapest", "Prague"), ("Berlin", "Prague"), ("Munich", "Prague")]

    others_on_prague = [("Prague", c) for c in others]

    print("=== Prague on other cities ===")
    for host, overlay in prague_on_others:
        plot_single(host, overlay, OUTPUT_DIR / f"prague_on_{host.lower()}.png")

    print("\n=== Other cities on Prague ===")
    for host, overlay in others_on_prague:
        plot_single(host, overlay, OUTPUT_DIR / f"{overlay.lower()}_on_prague.png")

    print("\n=== Grid overviews ===")
    plot_grid(
        prague_on_others,
        "Prague's transit network overlaid on European capitals  ·  1:1 scale",
        OUTPUT_DIR / "grid_prague_on_others.png",
    )
    plot_grid(
        others_on_prague,
        "European transit networks overlaid on Prague  ·  1:1 scale",
        OUTPUT_DIR / "grid_others_on_prague.png",
    )

    print(f"\nAll done! Images in ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
