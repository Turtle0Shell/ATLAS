import json
import os
import re
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# =====================================================================
# 1. CONFIGURATION & PORTABLE PATHS
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / "active_tiles_z13.json"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INTERVAL_SECONDS = 300  # 5-minute rotation cadence
MAX_WORKERS = 4         # Stays safely under TomTom's 5 req/sec QPS limit
MAX_FAILED_TILE_RATIO = 0.10  # Flag run as failed if >10% of tiles error out

QUOTA_HINTS = (
    "quota",
    "over_transaction_limit",
    "transaction",
    "monthly",
    "daily",
    "developer over",
)

WEATHER_POINTS = [
    {"id": "alex_east",    "zone": "Abu Qir / Montaza", "lat": 31.300, "lon": 30.050},
    {"id": "alex_central", "zone": "Downtown / Port",   "lat": 31.198, "lon": 29.909},
    {"id": "alex_amreya",  "zone": "Amreya / Mariout",  "lat": 31.020, "lon": 29.785},
    {"id": "alex_borg",    "zone": "New Borg El Arab",  "lat": 30.900, "lon": 29.635},
]

# Lean 10-variable Forecast + 6-variable Air Quality sets (1.0x Open-Meteo call cost)
OPEN_METEO_WEATHER_VARS = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "rain",
    "weather_code",
    "visibility",
    "wind_speed_10m",
    "wind_gusts_10m",
]
OPEN_METEO_AQ_VARS = [
    "pm10",
    "pm2_5",
    "dust",
    "aerosol_optical_depth",
    "nitrogen_dioxide",
    "european_aqi",
]

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    TILE_CONFIG = json.load(f)

API_MODE = TILE_CONFIG.get("api_mode", "orbis_v2")
ZOOM = TILE_CONFIG["zoom"]
BBOX = TILE_CONFIG["bbox"]
ORBIS_V2_ATTRIBUTES = TILE_CONFIG["orbis_v2_attributes"]
ORBIS_V1_TAGS = TILE_CONFIG.get("orbis_v1_tags", ",".join(TILE_CONFIG["all_tags"]))
ACTIVE_TILES_Z13 = [tuple(pair) for pair in TILE_CONFIG["active_tiles"]]


# =====================================================================
# 2. DYNAMIC 6-KEY POOL WITH 5-MIN ROTATION & INSTANT MID-RUN FAILOVER
# =====================================================================
@dataclass
class KeyState:
    name: str
    value: str
    exhausted: bool = False
    cooldown_until: float = 0.0
    rate_limit_hits: int = 0
    requests_ok: int = 0


class TomTomKeyPool:
    """Thread-safe 5-minute slot rotator with instant mid-run failover."""

    def __init__(self, interval_seconds: int = INTERVAL_SECONDS):
        raw_keys = sorted(
            (name, val.strip())
            for name, val in os.environ.items()
            if re.fullmatch(r"ATLAS\d+", name) and val.strip()
        )
        if not raw_keys:
            raise ValueError("No ATLAS01..ATLAS06 API key environment variables found.")

        self._lock = threading.Lock()
        self._keys = [KeyState(name=n, value=v) for n, v in raw_keys]

        slot = int(datetime.now(timezone.utc).timestamp() // interval_seconds)
        self._current_idx = slot % len(self._keys)
        self.failover_events: list[dict] = []

        print(
            f"[INFO] Loaded {len(self._keys)} TomTom keys. "
            f"Primary for this run: {self._keys[self._current_idx].name}"
        )

    def sanitize(self, text: object) -> str:
        """Scrub raw key values before logging in a public repo."""
        clean = str(text)
        for k in self._keys:
            clean = clean.replace(k.value, f"[{k.name}]")
        return clean

    def acquire_key(self) -> KeyState:
        while True:
            wait_seconds = 0.0
            with self._lock:
                now = time.monotonic()
                n = len(self._keys)

                for offset in range(n):
                    idx = (self._current_idx + offset) % n
                    candidate = self._keys[idx]
                    if not candidate.exhausted and candidate.cooldown_until <= now:
                        self._current_idx = idx
                        return candidate

                cooling = [k.cooldown_until - now for k in self._keys if not k.exhausted]
                if not cooling:
                    raise RuntimeError("All TomTom API keys are exhausted or rejected for this run.")
                wait_seconds = max(0.25, min(cooling))

            time.sleep(wait_seconds)

    def record_success(self, key_name: str):
        with self._lock:
            for k in self._keys:
                if k.name == key_name:
                    k.requests_ok += 1
                    return

    def report_limit_or_auth_error(self, key_name: str, status_code: int, body_snippet: str = ""):
        body_lower = body_snippet.lower()
        is_hard_exhaustion = (
            status_code in (401, 403)
            or any(hint in body_lower for hint in QUOTA_HINTS)
        )

        with self._lock:
            target_idx = next((i for i, k in enumerate(self._keys) if k.name == key_name), None)
            if target_idx is None:
                return
            k = self._keys[target_idx]
            if k.exhausted:
                return

            if is_hard_exhaustion:
                k.exhausted = True
                action = "retired_for_run"
            else:
                k.rate_limit_hits += 1
                if k.rate_limit_hits >= 3:
                    k.exhausted = True
                    action = "retired_after_3x_429"
                else:
                    k.cooldown_until = time.monotonic() + 15.0
                    action = f"cooldown_15s (hit {k.rate_limit_hits}/3)"

            if self._current_idx == target_idx:
                self._current_idx = (self._current_idx + 1) % len(self._keys)

            next_name = self._keys[self._current_idx].name
            self.failover_events.append({
                "from_key": key_name,
                "to_key": next_name,
                "status_code": status_code,
                "action": action,
            })
            print(f"[WARN] {key_name} returned HTTP {status_code} -> {action}; switching to {next_name}")

    def summary(self) -> dict:
        with self._lock:
            return {
                "requests_by_key": {k.name: k.requests_ok for k in self._keys if k.requests_ok > 0},
                "exhausted_keys": [k.name for k in self._keys if k.exhausted],
                "failover_events": list(self.failover_events),
            }


def create_http_session() -> requests.Session:
    session = requests.Session()
    # Retry 5xx server glitches only; let TomTomKeyPool handle 401/403/429 immediately
    retries = Retry(
        total=3,
        backoff_factor=0.8,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=12, pool_maxsize=12)
    session.mount("https://", adapter)
    return session


def tomtom_get_with_failover(
    session: requests.Session,
    key_pool: TomTomKeyPool,
    url: str,
    params: dict,
    headers: dict | None = None,
    timeout: int = 20,
) -> requests.Response:
    max_attempts = len(key_pool._keys) + 2

    for _ in range(max_attempts):
        key_state = key_pool.acquire_key()
        req_params = {**params, "key": key_state.value}

        try:
            resp = session.get(url, params=req_params, headers=headers, timeout=timeout)
        except requests.RequestException as exc:
            raise RuntimeError(key_pool.sanitize(exc)) from None

        if resp.status_code in (401, 403, 429):
            key_pool.report_limit_or_auth_error(
                key_state.name,
                resp.status_code,
                body_snippet=resp.text[:250],
            )
            continue

        if resp.status_code in (200, 204):
            key_pool.record_success(key_state.name)
        return resp

    raise RuntimeError("TomTom request failed after cycling through all available API keys.")


# =====================================================================
# 3. TOMTOM COLLECTORS (FLOW VECTOR TILES + INCIDENTS)
# =====================================================================
def fetch_single_tile(session: requests.Session, key_pool: TomTomKeyPool, x: int, y: int):
    if API_MODE == "orbis_v2":
        url = f"https://api.tomtom.com/maps/orbis/traffic/flow/vector/tile/{ZOOM}/{x}/{y}"
        params = {"apiVersion": "2", "attributes": ORBIS_V2_ATTRIBUTES}
    else:
        url = f"https://api.tomtom.com/maps/orbis/traffic/tile/flow/{ZOOM}/{x}/{y}.pbf"
        params = {"apiVersion": "1", "tags": ORBIS_V1_TAGS}

    resp = tomtom_get_with_failover(session, key_pool, url, params=params, timeout=20)
    if resp.status_code == 204 or not resp.content:
        return (x, y, None)  # Valid empty tile (no active flow at this timestamp)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {key_pool.sanitize(resp.text[:160])}")
    return (x, y, resp.content)


def collect_flow_tiles_zip(
    session: requests.Session,
    key_pool: TomTomKeyPool,
    timestamp_str: str,
    iso_now: str,
) -> tuple[Path, dict]:
    zip_path = OUTPUT_DIR / f"flow_tiles_{timestamp_str}.zip"
    manifest = {
        "captured_at_utc": iso_now,
        "api_mode": API_MODE,
        "zoom": ZOOM,
        "tags": TILE_CONFIG["all_tags"],
        "total_expected_tiles": len(ACTIVE_TILES_Z13),
        "downloaded_tiles": 0,
        "empty_204_tiles": 0,
        "failed_tiles": [],
        "key_pool_summary": {},
    }

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(fetch_single_tile, session, key_pool, x, y): (x, y)
                for (x, y) in ACTIVE_TILES_Z13
            }
            for future in as_completed(futures):
                x, y = futures[future]
                try:
                    tx, ty, pbf_bytes = future.result()
                    if pbf_bytes is None:
                        manifest["empty_204_tiles"] += 1
                    else:
                        zf.writestr(f"z{ZOOM}_x{tx}_y{ty}.pbf", pbf_bytes)
                        manifest["downloaded_tiles"] += 1
                except Exception as exc:
                    safe_err = key_pool.sanitize(exc)
                    print(f"[WARN] Failed tile ({x}, {y}): {safe_err}")
                    manifest["failed_tiles"].append({"x": x, "y": y, "error": safe_err})

        manifest["key_pool_summary"] = key_pool.summary()
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))

    print(
        f"[INFO] Packaged {manifest['downloaded_tiles']}/{len(ACTIVE_TILES_Z13)} tiles "
        f"(empty_204={manifest['empty_204_tiles']}, failed={len(manifest['failed_tiles'])}) "
        f"into {zip_path.name}"
    )
    return zip_path, manifest


def collect_incidents_json(
    session: requests.Session,
    key_pool: TomTomKeyPool,
    timestamp_str: str,
    iso_now: str,
) -> Path:
    json_path = OUTPUT_DIR / f"incidents_{timestamp_str}.json"

    url_v2 = "https://api.tomtom.com/maps/orbis/traffic/incidents/details"
    params_v2 = {"apiVersion": "2", "bbox": BBOX, "timeValidity": "present"}
    headers_v2 = {"Accept": "application/json", "Accept-Language": "en-GB"}

    resp = tomtom_get_with_failover(
        session, key_pool, url_v2, params=params_v2, headers=headers_v2, timeout=25
    )
    used_endpoint = "orbis_v2"

    # Only fall back to Orbis v1 on endpoint/schema errors (never waste quota on auth/rate errors)
    if resp.status_code in (400, 404, 410):
        print(f"[WARN] Incidents v2 returned HTTP {resp.status_code}; falling back to orbis_v1")
        url_v1 = "https://api.tomtom.com/maps/orbis/traffic/incidentDetails"
        fields_query = (
            "{incidents{type,geometry{type,coordinates},"
            "properties{id,iconCategory,magnitudeOfDelay,"
            "events{description,code,iconCategory},"
            "startTime,endTime,from,to,length,delay,"
            "roadNumbers,timeValidity,probabilityOfOccurrence,"
            "numberOfReports,lastReportTime,"
            "tmc{countryCode,tableNumber,tableVersion,direction,points{location,offset}}}}}"
        )
        params_v1 = {
            "apiVersion": "1",
            "bbox": BBOX,
            "fields": fields_query,
            "language": "en-GB",
            "timeValidityFilter": "present",
        }
        resp = tomtom_get_with_failover(session, key_pool, url_v1, params=params_v1, timeout=25)
        used_endpoint = "orbis_v1"

    if resp.status_code != 200:
        raise RuntimeError(
            f"Incidents HTTP {resp.status_code} ({used_endpoint}): {key_pool.sanitize(resp.text[:200])}"
        )

    raw_payload = resp.json()
    enriched_payload = {
        "captured_at_utc": iso_now,
        "api_mode": used_endpoint,
        "bbox": BBOX,
        "incident_count": len(raw_payload.get("incidents", [])),
        "data": raw_payload,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(enriched_payload, f, ensure_ascii=False, indent=2)

    print(
        f"[INFO] Saved {enriched_payload['incident_count']} incidents into "
        f"{json_path.name} (via {used_endpoint})"
    )
    return json_path


# =====================================================================
# 4. OPEN-METEO COLLECTOR (HOURLY 4-POINT FORECAST + AIR QUALITY)
# =====================================================================
def collect_weather_json(session: requests.Session, timestamp_str: str, iso_now: str) -> Path:
    json_path = OUTPUT_DIR / f"weather_{timestamp_str}.json"
    lats = ",".join(str(p["lat"]) for p in WEATHER_POINTS)
    lons = ",".join(str(p["lon"]) for p in WEATHER_POINTS)

    fc_resp = session.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lats,
            "longitude": lons,
            "current": ",".join(OPEN_METEO_WEATHER_VARS),
            "cell_selection": "land",
            "timezone": "Africa/Cairo",
        },
        timeout=20,
    )
    fc_resp.raise_for_status()
    fc_data = fc_resp.json()
    fc_list = fc_data if isinstance(fc_data, list) else [fc_data]

    aq_resp = session.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": lats,
            "longitude": lons,
            "current": ",".join(OPEN_METEO_AQ_VARS),
            "cell_selection": "land",
            "timezone": "Africa/Cairo",
        },
        timeout=20,
    )
    aq_resp.raise_for_status()
    aq_data = aq_resp.json()
    aq_list = aq_data if isinstance(aq_data, list) else [aq_data]

    locations = []
    for i, pt in enumerate(WEATHER_POINTS):
        locations.append({
            **pt,
            "forecast": fc_list[i],
            "air_quality": aq_list[i],
        })

    payload = {
        "captured_at_utc": iso_now,
        "provider": "open-meteo",
        "point_count": len(locations),
        "locations": locations,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[INFO] Saved 4-point Open-Meteo Forecast + Air Quality into {json_path.name}")
    return json_path


# =====================================================================
# 5. GOOGLE DRIVE UPLOAD (WITH RETRIES & DAILY YYYY-MM-DD PARTITIONING)
# =====================================================================
def get_drive_service():
    scope = os.environ.get("GDRIVE_SCOPE", "https://www.googleapis.com/auth/drive.file").strip()
    creds = Credentials(
        token=None,
        refresh_token=os.environ["GDRIVE_REFRESH_TOKEN"].strip(),
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["GDRIVE_CLIENT_ID"].strip(),
        client_secret=os.environ["GDRIVE_CLIENT_SECRET"].strip(),
        scopes=[scope],
    )
    creds.refresh(Request())
    return build("drive", "v3", credentials=creds)


def get_or_create_daily_folder(service, parent_folder_id: str, date_str: str) -> str:
    folder_name = f"date={date_str}"
    query = (
        f"name = '{folder_name}' and "
        f"'{parent_folder_id}' in parents and "
        f"mimeType = 'application/vnd.google-apps.folder' and "
        f"trashed = false"
    )
    results = (
        service.files()
        .list(q=query, spaces="drive", fields="files(id, name)")
        .execute(num_retries=3)
    )
    files = results.get("files", [])
    if files:
        return files[0]["id"]

    folder_metadata = {
        "name": folder_name,
        "mimeType": "application/vnd.google-apps.folder",
        "parents": [parent_folder_id],
    }
    created = service.files().create(body=folder_metadata, fields="id").execute(num_retries=3)
    return created["id"]


def upload_file_to_drive(service, local_path: Path, parent_folder_id: str, mime_type: str):
    file_metadata = {
        "name": local_path.name,
        "parents": [parent_folder_id],
    }
    media = MediaFileUpload(str(local_path), mimetype=mime_type, resumable=True)
    uploaded = (
        service.files()
        .create(body=file_metadata, media_body=media, fields="id, name")
        .execute(num_retries=3)
    )
    print(f"[INFO] Uploaded {uploaded['name']} to Google Drive (File ID: {uploaded['id']})")


# =====================================================================
# 6. MAIN ENTRYPOINT (DECOUPLED STREAMS + HONEST EXIT CODE)
# =====================================================================
def main():
    now_utc = datetime.now(timezone.utc)
    timestamp_str = now_utc.strftime("%Y%m%d_%H%M")
    date_str = now_utc.strftime("%Y-%m-%d")
    iso_now = now_utc.isoformat()

    force_weather = os.environ.get("FORCE_WEATHER", "false").strip().lower() == "true"
    run_weather = force_weather or (now_utc.minute < 5)

    print(f"=== Starting ATLAS Bronze Collection ({iso_now}) ===")
    session = create_http_session()
    key_pool = TomTomKeyPool(interval_seconds=INTERVAL_SECONDS)

    errors: list[str] = []
    flow_path: Path | None = None
    incidents_path: Path | None = None
    weather_path: Path | None = None

    # 1. Collect Traffic Flow Vector Tiles
    try:
        flow_path, manifest = collect_flow_tiles_zip(session, key_pool, timestamp_str, iso_now)
        fail_ratio = len(manifest["failed_tiles"]) / max(1, manifest["total_expected_tiles"])
        if fail_ratio > MAX_FAILED_TILE_RATIO:
            errors.append(
                f"Flow tile failure rate too high: {len(manifest['failed_tiles'])}/"
                f"{manifest['total_expected_tiles']} failed."
            )
    except Exception as exc:
        errors.append(f"Flow collection failed: {key_pool.sanitize(exc)}")

    # 2. Collect Traffic Incidents (independent of Flow)
    try:
        incidents_path = collect_incidents_json(session, key_pool, timestamp_str, iso_now)
    except Exception as exc:
        errors.append(f"Incidents collection failed: {key_pool.sanitize(exc)}")

    # 3. Collect Open-Meteo Weather + Air Quality (hourly or when forced)
    if run_weather:
        try:
            weather_path = collect_weather_json(session, timestamp_str, iso_now)
        except Exception as exc:
            errors.append(f"Weather collection failed: {exc}")
    else:
        print(f"[INFO] Skipping hourly weather on minute :{now_utc.minute:02d}")

    print(f"[INFO] TomTom key usage summary: {json.dumps(key_pool.summary())}")

    # 4. Upload each collected artifact independently to Google Drive
    try:
        drive_service = get_drive_service()
    except Exception as exc:
        errors.append(f"Google Drive auth failed: {exc}")
        drive_service = None

    if drive_service is not None:
        uploads = [
            ("flow", flow_path, os.environ.get("GDRIVE_FLOW_FOLDER_ID", "").strip(), "application/zip"),
            ("incidents", incidents_path, os.environ.get("GDRIVE_INCIDENTS_FOLDER_ID", "").strip(), "application/json"),
            ("weather", weather_path, os.environ.get("GDRIVE_WEATHER_FOLDER_ID", "").strip(), "application/json"),
        ]
        for label, path, root_folder_id, mime_type in uploads:
            if path is None:
                continue
            if not root_folder_id:
                errors.append(f"Missing Drive folder ID secret for '{label}'.")
                continue
            try:
                daily_id = get_or_create_daily_folder(drive_service, root_folder_id, date_str)
                upload_file_to_drive(drive_service, path, daily_id, mime_type)
            except Exception as exc:
                errors.append(f"Drive upload failed for '{label}': {exc}")

    if errors:
        print("=== ATLAS Bronze Collection Finished WITH ERRORS ===")
        for err in errors:
            print(f"[ERROR] {err}")
        sys.exit(1)

    print("=== ATLAS Bronze Collection Completed Successfully ===")


if __name__ == "__main__":
    main()