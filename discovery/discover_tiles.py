import json
import math
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import contextily as ctx
import folium
import geopandas as gpd
import mapbox_vector_tile
import matplotlib.pyplot as plt
import mercantile
import osmnx as ox
import requests
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from shapely.geometry import Polygon, box, shape
from shapely.ops import transform, unary_union


# =====================================================================
# 1. CONFIGURATION
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent

OUTPUT_CONFIG = REPO_ROOT / "pipelines" / "tomtom" / "active_tiles_z13.json"
OUTPUT_GEOJSON = BASE_DIR / "alexandria_clipped.geojson"
OUTPUT_STATIC_MAP = BASE_DIR / "alexandria_roads_esri.png"
OUTPUT_INTERACTIVE_MAP = BASE_DIR / "alexandria_roads_esri.html"

ZOOM = 13
API_MODE = "orbis_v2"
ALEXANDRIA_OSM_ID = "R3061846"  # Official OSM relation for Alexandria Governorate

ESRI_WORLD_STREET_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Street_Map/MapServer/tile/{z}/{y}/{x}"
)

# Boundary controls:
# - MIN_LAT = 30.82 cuts the southern desert tail toward Saint Moses Monastery.
# - BORG_EXT_WEST = 29.46 encloses New & Old Borg El Arab, Industrial City, and Taposiris Magna.
# - MIN_SEGMENTS_PER_TILE = 1 keeps every tile with >=1 road inside the polygon.
MIN_LAT = 30.82
MAX_LAT = 31.36
BORG_EXT_WEST = 29.46
MIN_SEGMENTS_PER_TILE = 1

ALL_TAGS = [
    "road_category",
    "road_subcategory",
    "relative_speed",
    "left_hand_traffic",
    "road_closure",
    "display_class",
    "absolute_speed",
    "part_of_two_way_road",
    "openlr",
]
ORBIS_V2_ATTRIBUTES = f"tags({','.join(ALL_TAGS)})"
ORBIS_V1_TAGS = ",".join(ALL_TAGS)

WEATHER_POINTS = {
    "alex_east": (31.300, 30.050),
    "alex_central": (31.198, 29.909),
    "alex_amreya": (31.020, 29.785),
    "alex_borg": (30.900, 29.635),
}

# High-contrast styling over Esri WorldStreetMap
ROAD_STYLE = {
    "motorway":  {"color": "#d7191c", "lw": 2.4, "zorder": 6, "label": "Motorway"},
    "trunk":     {"color": "#fdae61", "lw": 2.0, "zorder": 5, "label": "Trunk / Highway"},
    "primary":   {"color": "#0571b0", "lw": 1.5, "zorder": 4, "label": "Primary Arterial"},
    "secondary": {"color": "#1a9641", "lw": 1.1, "zorder": 3, "label": "Secondary Road"},
    "tertiary":  {"color": "#8c510a", "lw": 0.9, "zorder": 2, "label": "Tertiary Road"},
    "street":    {"color": "#7b3294", "lw": 0.7, "zorder": 1, "label": "Local Street / Other"},
}


def normalize_road_category(raw_cat) -> str:
    if not raw_cat:
        return "street"
    cat = str(raw_cat).lower().replace("_link", "")
    return cat if cat in ROAD_STYLE else "street"


# =====================================================================
# 2. FETCH OSMNX BOUNDARY + FIX BORG EL ARAB + TRIM SEA & DESERT TAIL
# =====================================================================
def get_fixed_alexandria_polygon():
    try:
        gdf = ox.geocode_to_gdf(ALEXANDRIA_OSM_ID, by_osmid=True)
    except Exception:
        gdf = ox.geocode_to_gdf("Alexandria Governorate, Egypt")

    raw_poly = gdf.geometry.iloc[0]

    # Western extension to recover New & Old Borg El Arab + Route 40 coast
    borg_extension = Polygon([
        (29.62, 31.02),
        (BORG_EXT_WEST, 30.95),
        (BORG_EXT_WEST, MIN_LAT),
        (29.62, MIN_LAT),
    ])

    # Coastal-hugging land mask: trims OSM's 12nm Mediterranean sea waters
    coastal_land_mask = Polygon([
        (BORG_EXT_WEST - 0.01, MIN_LAT),
        (BORG_EXT_WEST - 0.01, 30.96),
        (29.85, 31.23),
        (30.08, MAX_LAT),
        (30.18, MAX_LAT),
        (30.18, MIN_LAT),
    ])

    clipped_poly = unary_union([raw_poly, borg_extension]).intersection(coastal_land_mask)

    geojson_out = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "name": "Alexandria + Borg El Arab (Clipped)",
                    "min_lat_cutoff": MIN_LAT,
                    "west_extension_lon": BORG_EXT_WEST,
                },
                "geometry": clipped_poly.__geo_interface__,
            }
        ],
    }
    with open(OUTPUT_GEOJSON, "w", encoding="utf-8") as f:
        json.dump(geojson_out, f, indent=2)

    return clipped_poly


def estimate_bbox_area_km2(west: float, south: float, east: float, north: float) -> float:
    mid_lat_rad = math.radians((south + north) / 2.0)
    height_km = (north - south) * 111.32
    width_km = (east - west) * 111.32 * math.cos(mid_lat_rad)
    return width_km * height_km


# =====================================================================
# 3. PROBE TOMTOM ORBIS V2 VECTOR TILES & COLLECT SEGMENT ATTRIBUTES
# =====================================================================
def decode_tile_to_wgs84_features(pbf_bytes: bytes, x: int, y: int, zoom: int):
    decoded = mapbox_vector_tile.decode(pbf_bytes)
    xb = mercantile.xy_bounds(x, y, zoom)  # Web Mercator (left, bottom, right, top)

    features = []
    for layer_data in decoded.values():
        extent = float(layer_data.get("extent", 4096))

        def tile_px_to_lonlat(px, py, z=None):
            mx = xb.left + (px / extent) * (xb.right - xb.left)
            my = xb.bottom + (py / extent) * (xb.top - xb.bottom)
            lon, lat = mercantile.lnglat(mx, my)
            return (lon, lat)

        for feat in layer_data.get("features", []):
            geom = transform(tile_px_to_lonlat, shape(feat["geometry"]))
            props = feat.get("properties", {})
            features.append((geom, props))

    return features


def probe_tiles(candidate_tiles, clipped_poly, api_key: str):
    session = requests.Session()
    active_tiles = []
    tile_segment_counts = {}
    empty_tiles = 0
    outside_only_tiles = 0
    sparse_dropped_tiles = 0
    total_raw_segments = 0
    total_inside_segments = 0
    observed_tags = set()
    segment_records = []

    print(f"[INFO] Probing {len(candidate_tiles)} candidate z{ZOOM} tiles against TomTom...")
    for idx, (x, y) in enumerate(candidate_tiles, start=1):
        url = f"https://api.tomtom.com/maps/orbis/traffic/flow/vector/tile/{ZOOM}/{x}/{y}"
        params = {
            "apiVersion": "2",
            "key": api_key,
            "attributes": ORBIS_V2_ATTRIBUTES,
        }
        resp = session.get(url, params=params, timeout=20)

        if resp.status_code == 204 or not resp.content:
            empty_tiles += 1
            time.sleep(0.22)
            continue

        resp.raise_for_status()
        features = decode_tile_to_wgs84_features(resp.content, x, y, ZOOM)

        if not features:
            empty_tiles += 1
            time.sleep(0.22)
            continue

        tile_inside_records = []
        for geom, props in features:
            if geom.intersects(clipped_poly):
                observed_tags.update(props.keys())
                cat_norm = normalize_road_category(props.get("road_category"))
                tile_inside_records.append({
                    "geometry": geom,
                    "tile": f"{x},{y}",
                    "road_category": props.get("road_category", "unknown"),
                    "cat_group": cat_norm,
                    "absolute_speed": props.get("absolute_speed"),
                    "relative_speed": props.get("relative_speed"),
                    "display_class": props.get("display_class"),
                    "road_closure": props.get("road_closure", False),
                })

        inside_count = len(tile_inside_records)
        if inside_count == 0:
            outside_only_tiles += 1
        elif inside_count < MIN_SEGMENTS_PER_TILE:
            sparse_dropped_tiles += 1
        else:
            active_tiles.append([x, y])
            tile_segment_counts[(x, y)] = inside_count
            total_raw_segments += len(features)
            total_inside_segments += inside_count
            segment_records.extend(tile_inside_records)

        if idx % 15 == 0 or idx == len(candidate_tiles):
            print(f"  -> Checked {idx}/{len(candidate_tiles)} | Active: {len(active_tiles)} | Segments: {total_inside_segments}")

        time.sleep(0.22)  # Stay under 5 req/sec

    return {
        "active_tiles": active_tiles,
        "tile_segment_counts": tile_segment_counts,
        "empty_tiles": empty_tiles,
        "outside_only_tiles": outside_only_tiles,
        "sparse_dropped_tiles": sparse_dropped_tiles,
        "total_raw_segments": total_raw_segments,
        "total_inside_segments": total_inside_segments,
        "observed_tags": sorted(observed_tags),
        "segment_records": segment_records,
    }


# =====================================================================
# 4. STATIC BASEMAP PLOT (ESRI WORLDSTREETMAP ONLY)
# =====================================================================
def save_static_basemap(clipped_poly, active_tiles, segment_records):
    if not segment_records:
        print("[WARN] No segments found—skipping static map.")
        return

    seg_gdf = gpd.GeoDataFrame(segment_records, crs="EPSG:4326").to_crs(epsg=3857)
    poly_gdf = gpd.GeoDataFrame([{"geometry": clipped_poly}], crs="EPSG:4326").to_crs(epsg=3857)

    tile_boxes = [box(*mercantile.bounds(tx, ty, ZOOM)) for tx, ty in active_tiles]
    tiles_gdf = gpd.GeoDataFrame(geometry=tile_boxes, crs="EPSG:4326").to_crs(epsg=3857)

    weather_gdf = gpd.GeoDataFrame(
        [{"name": k, "geometry": shape({"type": "Point", "coordinates": [lon, lat]})}
         for k, (lat, lon) in WEATHER_POINTS.items()],
        crs="EPSG:4326",
    ).to_crs(epsg=3857)

    fig, ax = plt.subplots(figsize=(15, 11))

    # 1. Active z13 tile grid
    tiles_gdf.boundary.plot(ax=ax, color="#2b7de9", linewidth=0.55, linestyle=":", alpha=0.55, zorder=1)

    # 2. Discovered TomTom segments colored by road hierarchy
    counts = Counter(seg_gdf["cat_group"])
    legend_handles = []
    draw_order = ["street", "tertiary", "secondary", "primary", "trunk", "motorway"]
    for cat in draw_order:
        subset = seg_gdf[seg_gdf["cat_group"] == cat]
        if subset.empty:
            continue
        style = ROAD_STYLE[cat]
        subset.plot(
            ax=ax,
            color=style["color"],
            linewidth=style["lw"],
            alpha=0.92,
            zorder=style["zorder"] + 1,
        )

    for cat in reversed(draw_order):
        if counts[cat] > 0:
            style = ROAD_STYLE[cat]
            legend_handles.append(
                Line2D([0], [0], color=style["color"], lw=style["lw"] + 1.0,
                       label=f"{style['label']} ({counts[cat]:,})")
            )

    # 3. Clipped target boundary
    poly_gdf.boundary.plot(ax=ax, color="#111111", linewidth=2.0, linestyle="--", zorder=9)
    legend_handles.append(Line2D([0], [0], color="#111111", lw=2.0, ls="--", label="Target Boundary"))
    legend_handles.append(Patch(edgecolor="#2b7de9", facecolor="none", ls=":", label=f"Active z{ZOOM} Tiles ({len(active_tiles)})"))

    # 4. Weather sampling points
    weather_gdf.plot(ax=ax, color="#ffd700", edgecolor="#111111", marker="*", markersize=180, zorder=10)
    for _, row in weather_gdf.iterrows():
        ax.annotate(
            row["name"],
            (row.geometry.x, row.geometry.y),
            xytext=(7, 5),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#333333", alpha=0.88),
            zorder=11,
        )
    legend_handles.append(
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#ffd700",
               markeredgecolor="#111111", markersize=12, label="Open-Meteo Weather Points")
    )

    minx, miny, maxx, maxy = poly_gdf.total_bounds
    pad_x = (maxx - minx) * 0.04
    pad_y = (maxy - miny) * 0.06
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)

    # 5. Esri WorldStreetMap basemap only
    ctx.add_basemap(
        ax,
        source=ctx.providers.Esri.WorldStreetMap,
        zoom="auto",
        attribution_size=7,
    )

    ax.set_axis_off()
    ax.set_title(
        f"ATLAS Expanded Alexandria & Borg El Arab — {len(active_tiles)} Active z{ZOOM} Tiles ({len(seg_gdf):,} TomTom Segments)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUTPUT_STATIC_MAP, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved Esri static PNG to {OUTPUT_STATIC_MAP}")


# =====================================================================
# 5. INTERACTIVE FOLIUM HTML MAP (ESRI WORLDSTREETMAP ONLY)
# =====================================================================
def round_coords(geom, decimals=5):
    return transform(lambda x, y, z=None: (round(x, decimals), round(y, decimals)), geom)


def save_interactive_map(clipped_poly, active_tiles, tile_segment_counts, segment_records):
    m = folium.Map(
        location=[31.08, 29.78],
        zoom_start=11,
        tiles=None,
        prefer_canvas=True,
    )

    # Single Esri WorldStreetMap base layer
    folium.TileLayer(
        tiles=ESRI_WORLD_STREET_URL,
        attr="Tiles © Esri — Source: Esri, DeLorme, NAVTEQ, TomTom, Intermap, iPC, USGS, FAO, NPS, NRCAN, GeoBase, Kadaster NL, Ordnance Survey, Esri Japan, METI, Esri China (Hong Kong), and the GIS User Community",
        name="Esri WorldStreetMap",
        control=False,
    ).add_to(m)

    # Overlay 1: Target Boundary
    boundary_group = folium.FeatureGroup(name="Target Boundary (Alex + Borg El Arab)", show=True)
    folium.GeoJson(
        clipped_poly.__geo_interface__,
        style_function=lambda _: {"color": "#111111", "weight": 2.5, "dashArray": "6,4", "fillOpacity": 0.03},
    ).add_to(boundary_group)
    boundary_group.add_to(m)

    # Overlay 2: Active z13 Tile Grid
    tiles_group = folium.FeatureGroup(name=f"Active z{ZOOM} Tiles ({len(active_tiles)})", show=False)
    tile_features = []
    for tx, ty in active_tiles:
        tb = mercantile.bounds(tx, ty, ZOOM)
        tile_features.append({
            "type": "Feature",
            "properties": {
                "tile": f"z{ZOOM}_x{tx}_y{ty}",
                "segments": tile_segment_counts.get((tx, ty), 0),
            },
            "geometry": round_coords(box(tb.west, tb.south, tb.east, tb.north)).__geo_interface__,
        })
    folium.GeoJson(
        {"type": "FeatureCollection", "features": tile_features},
        style_function=lambda _: {"color": "#2b7de9", "weight": 1, "fillOpacity": 0.06},
        tooltip=folium.GeoJsonTooltip(fields=["tile", "segments"], aliases=["Tile:", "Segments inside:"]),
    ).add_to(tiles_group)
    tiles_group.add_to(m)

    # Overlay 3: Discovered TomTom Road Segments colored by road_category
    roads_group = folium.FeatureGroup(name=f"TomTom Discovered Roads ({len(segment_records):,})", show=True)
    road_features = [
        {
            "type": "Feature",
            "properties": {
                "cat_group": rec["cat_group"],
                "road_category": rec["road_category"],
                "absolute_speed": rec["absolute_speed"],
                "relative_speed": rec["relative_speed"],
                "tile": rec["tile"],
            },
            "geometry": round_coords(rec["geometry"]).__geo_interface__,
        }
        for rec in segment_records
    ]
    folium.GeoJson(
        {"type": "FeatureCollection", "features": road_features},
        style_function=lambda feat: {
            "color": ROAD_STYLE[feat["properties"]["cat_group"]]["color"],
            "weight": max(1.4, ROAD_STYLE[feat["properties"]["cat_group"]]["lw"] * 1.4),
            "opacity": 0.90,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["road_category", "absolute_speed", "relative_speed", "tile"],
            aliases=["Category:", "Speed (km/h):", "Relative Speed:", "Tile (x,y):"],
        ),
    ).add_to(roads_group)
    roads_group.add_to(m)

    # Overlay 4: Open-Meteo Weather Points
    weather_group = folium.FeatureGroup(name="Open-Meteo Weather Points (4)", show=True)
    for name, (lat, lon) in WEATHER_POINTS.items():
        folium.CircleMarker(
            location=[lat, lon],
            radius=7,
            color="#111111",
            weight=2,
            fill=True,
            fill_color="#ffd700",
            fill_opacity=1.0,
            tooltip=f"Weather Point: {name} ({lat}, {lon})",
        ).add_to(weather_group)
    weather_group.add_to(m)

    # Floating Legend
    legend_items = "".join(
        f'<div style="margin:3px 0;"><span style="display:inline-block;width:16px;height:4px;'
        f'background:{s["color"]};vertical-align:middle;margin-right:6px;"></span>{s["label"]}</div>'
        for s in ROAD_STYLE.values()
    )
    legend_html = f"""
    <div style="position:fixed;bottom:25px;left:25px;z-index:9999;background:rgba(255,255,255,0.93);
                padding:10px 12px;border-radius:6px;border:1px solid #888;font-family:sans-serif;font-size:12px;">
        <div style="font-weight:bold;margin-bottom:5px;">TomTom Road Categories</div>
        {legend_items}
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    folium.LayerControl(collapsed=False).add_to(m)

    m.save(str(OUTPUT_INTERACTIVE_MAP))
    print(f"[INFO] Saved Esri interactive HTML map to {OUTPUT_INTERACTIVE_MAP}")


# =====================================================================
# 6. MAIN
# =====================================================================
def main():
    api_key = os.environ.get("TOMTOM_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Set TOMTOM_API_KEY environment variable before running.")

    clipped_poly = get_fixed_alexandria_polygon()
    west, south, east, north = clipped_poly.bounds
    bbox_str = f"{west:.7f},{south:.7f},{east:.7f},{north:.7f}"
    area_km2 = estimate_bbox_area_km2(west, south, east, north)

    print(f"[INFO] Fixed BBOX: {bbox_str} (~{area_km2:,.0f} km²; TomTom Incidents cap is 10,000 km²)")

    candidate_tiles = [
        (t.x, t.y)
        for t in mercantile.tiles(west, south, east, north, zooms=[ZOOM])
        if clipped_poly.intersects(box(*mercantile.bounds(t)))
    ]

    result = probe_tiles(candidate_tiles, clipped_poly, api_key)
    n_tiles = len(result["active_tiles"])

    config_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "api_mode": API_MODE,
        "zoom": ZOOM,
        "bbox": bbox_str,
        "min_lat_cutoff": MIN_LAT,
        "west_extension_lon": BORG_EXT_WEST,
        "all_tags": ALL_TAGS,
        "orbis_v2_attributes": ORBIS_V2_ATTRIBUTES,
        "orbis_v1_tags": ORBIS_V1_TAGS,
        "summary": {
            "candidate_polygon_tiles": len(candidate_tiles),
            "empty_water_or_desert_tiles": result["empty_tiles"],
            "tiles_with_roads_only_outside_polygon": result["outside_only_tiles"],
            "sparse_dropped_tiles": result["sparse_dropped_tiles"],
            "active_non_empty_tiles": n_tiles,
            "total_segments_inside_polygon": result["total_inside_segments"],
            "total_raw_segments_in_active_tiles": result["total_raw_segments"],
            "observed_tags": result["observed_tags"],
        },
        "active_tiles": result["active_tiles"],
    }

    with open(OUTPUT_CONFIG, "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)

    print(f"\n=== SUMMARY: {n_tiles} Active Tiles | {result['total_inside_segments']:,} Segments ===")
    for interval_min, runs_31d in [(10, 4464), (5, 8928)]:
        for keys in (4, 5, 6):
            per_key = (runs_31d * n_tiles) / keys
            status = "OK" if per_key <= 190_000 else ("TIGHT" if per_key <= 200_000 else "OVER 200K")
            print(f"  {interval_min:2d}-min | {keys} accounts -> {per_key:9,.0f} tiles/account/31d [{status}]")

    save_static_basemap(clipped_poly, result["active_tiles"], result["segment_records"])
    save_interactive_map(clipped_poly, result["active_tiles"], result["tile_segment_counts"], result["segment_records"])


if __name__ == "__main__":
    main()