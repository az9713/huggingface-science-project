"""Reproducible Bay Area temperature benchmark. No credentials or uploads.

python benchmark.py --stage smoke
python benchmark.py --stage develop
python benchmark.py --stage release  # requires frozen development selection
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
import shutil
from tempfile import NamedTemporaryFile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import eccodes as ec
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
NATIVE_LOCK = threading.RLock()
IEM_LOCK = threading.Lock()
NETWORK_LOCK = threading.Lock()
IEM_LAST = 0.0
NETWORK = {"requests": 0, "bytes": 0, "cache_hits": 0}
GROUP = {s: ("coast/bay" if s in ("SFO", "HAF", "OAK") else "other")
         for s in ("SFO", "HAF", "OAK", "SJC", "LVK", "CCR", "STS", "APC")}
FIELDS = {
    "temperature": (":TMP:2 m above ground:", "2t", "K"),
    "elevation": (":HGT:surface:", "orog", "m"),
    "land": (":LAND:surface:", "lsm", "(0 - 1)"),
    "u": (":UGRD:10 m above ground:", "10u", "m s**-1"),
    "v": (":VGRD:10 m above ground:", "10v", "m s**-1"),
    "rh": (":RH:2 m above ground:", "2r", "%"),
}
GRID_KEYS = ("gridType", "Ni", "Nj", "latitudeOfFirstGridPointInDegrees",
             "longitudeOfFirstGridPointInDegrees", "iDirectionIncrementInDegrees",
             "jDirectionIncrementInDegrees", "iScansNegatively", "jScansPositively",
             "jPointsAreConsecutive", "alternativeRowScanning")
GRID = ("regular_ll", 1440, 721, 90.0, 0.0, 0.25, 0.25, 0, 0, 0, 0)
METHODS = {
    "Nearest grid": "gfs_nearest_c", "Bilinear": "gfs_bilinear_c",
    "Fixed elevation": "fixed_elevation_c", "Land-aware": "land_c",
    "Bilinear mean bias": "bilinear_mean_c", "Bilinear median bias": "bilinear_median_c",
    "Land mean bias": "land_mean_c", "Land median bias": "land_median_c",
    "Training seasonal median": "climatology_c", "24h persistence": "persistence_c",
    "Flow ridge a=1": "ridge_1_c", "Flow ridge a=10": "ridge_10_c",
    "Flow ridge a=100": "ridge_100_c", "GFS MOS": "mos_c", "HRRR nearest": "hrrr_c",
}


def digest(body):
    return sha256(body).hexdigest()


def atomic_write(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(body)
            handle.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, json.dumps(value, indent=2, allow_nan=False).encode())


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_url(url, cache, byte_range=None):
    """Content-checked raw cache; pace all IEM requests; bounded retries."""
    global IEM_LAST
    key = digest(json.dumps([url, byte_range]).encode())
    path = cache / (key + ".bin")
    meta_path = cache / (key + ".json")
    if path.exists() and meta_path.exists():
        body = path.read_bytes()
        meta = json.loads(meta_path.read_text())
        if digest(body) != meta["sha256"]:
            raise ValueError(f"Raw cache checksum mismatch: {path}")
        with NETWORK_LOCK:
            NETWORK["cache_hits"] += 1
        return body, meta
    headers = {"User-Agent": "BayAreaTemperatureBenchmark/2.0"}
    if byte_range:
        start, stop = byte_range
        headers["Range"] = f"bytes={start}-{stop-1}"
    for attempt in range(5):
        try:
            if "mesonet.agron.iastate.edu" in url:
                with IEM_LOCK:
                    time.sleep(max(0, 1.1 - (time.monotonic() - IEM_LAST)))
                    IEM_LAST = time.monotonic()
            with urlopen(Request(url, headers=headers), timeout=60) as r:
                if byte_range and (r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{stop-1}/")):
                    raise ValueError("Server ignored byte range: " + url)
                body = r.read() if not byte_range else r.read(stop-start+1)
                if byte_range and len(body) != stop-start:
                    raise OSError("Incomplete byte range")
            meta = {"url": url, "byte_range_exclusive": byte_range, "sha256": digest(body),
                    "bytes": len(body), "retrieved_utc": utc_now()}
            atomic_write(path, body)
            write_json(meta_path, meta)
            with NETWORK_LOCK:
                NETWORK["requests"] += 1
                NETWORK["bytes"] += len(body)
            return body, meta
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                raise
            delay = 2 ** attempt
            retry = error.headers.get("Retry-After", "")
            if retry.isdigit():
                delay = max(delay, int(retry))
            elif retry:
                try:
                    delay = max(delay, (parsedate_to_datetime(retry)-datetime.now(timezone.utc)).total_seconds())
                except ValueError:
                    pass
            time.sleep(min(60, max(1, delay)))
        except (URLError, OSError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def field_range(lines, label):
    hits = [i for i, line in enumerate(lines) if label in line]
    if len(hits) != 1 or hits[0] + 1 >= len(lines):
        raise ValueError("Expected a unique indexed field: " + label)
    a, b = (int(lines[i].split(":")[1]) for i in (hits[0], hits[0]+1))
    if a >= b:
        raise ValueError("Invalid indexed byte offsets")
    return a, b


def validate_time(message, day):
    get = lambda k: ec.codes_get(message, k)
    tomorrow = day + timedelta(days=1)
    if (get("dataDate"), get("dataTime"), get("endStep"), get("validityDate"), get("validityTime")) != (
        int(day.strftime("%Y%m%d")), 0, 24, int(tomorrow.strftime("%Y%m%d")), 0):
        raise ValueError("Wrong forecast initialization, lead or valid time")


def decode_global(body, day, short_name, units):
    # Lock from message construction through release, including lazy native parsers.
    # Concurrent I/O remains outside this lock.
    with NATIVE_LOCK:
        message = ec.codes_new_from_message(body)
        try:
            validate_time(message, day)
            if (ec.codes_get(message, "shortName"), ec.codes_get(message, "units")) != (short_name, units):
                raise ValueError(f"Wrong parameter/units: {short_name}, {ec.codes_get(message, 'shortName')}, {ec.codes_get(message, 'units')}")
            if tuple(ec.codes_get(message, key) for key in GRID_KEYS) != GRID:
                raise ValueError("Unexpected GFS grid")
            return ec.codes_get_values(message).reshape(721, 1440)
        finally:
            ec.codes_release(message)


def corners_and_weights(field, lat, lon):
    y, x = (90-lat)/0.25, (lon % 360)/0.25
    j, i = np.floor(y).astype(int), np.floor(x).astype(int)
    dy, dx = y-j, x-i
    corners = np.stack([field[j, i], field[j, i+1], field[j+1, i], field[j+1, i+1]], axis=1)
    weights = np.stack([(1-dy)*(1-dx), (1-dy)*dx, dy*(1-dx), dy*dx], axis=1)
    return corners, weights, field[j+(dy>0.5), i+(dx>0.5)]


def haversine_km(lat, lon, lats, lons):
    p1, p2 = np.radians(lat), np.radians(lats)
    dp, dl = p2-p1, np.radians(lons-lon)
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 6371.0 * 2*np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def sample_forecast(fields, stations):
    lat, lon = stations.lat.to_numpy(), stations.lon.to_numpy()
    temp, weights, nearest = corners_and_weights(fields["temperature"], lat, lon)
    land, _, _ = corners_and_weights(fields["land"], lat, lon)
    terrain, _, _ = corners_and_weights(fields["elevation"], lat, lon)
    land_weights = weights * (land >= 0.5)
    denominator = land_weights.sum(axis=1)
    renormalized = land_weights / np.maximum(denominator[:, None], 1e-15)
    land_temp, land_height = (temp*renormalized).sum(axis=1), (terrain*renormalized).sum(axis=1)
    fallback_dist = np.zeros(len(stations))
    for k in np.flatnonzero(denominator < 0.05):
        j = int(round((90-lat[k])/0.25)); i = int(round((lon[k] % 360)/0.25))
        jj, ii = np.meshgrid(np.arange(j-4, j+5), np.arange(i-4, i+5), indexing="ij")
        good = fields["land"][jj, ii] >= 0.5
        if not good.any():
            raise ValueError("No land point in the preregistered +/-1 degree box")
        js, ix = jj[good], ii[good]
        distances = haversine_km(lat[k], lon[k] % 360, 90-js*0.25, ix*0.25)
        chosen = np.argmin(distances)
        j0, i0 = js[chosen], ix[chosen]
        land_temp[k], land_height[k] = fields["temperature"][j0, i0], fields["elevation"][j0, i0]
        fallback_dist[k] = distances[chosen]
    sampled = pd.DataFrame({"station": stations.station, "gfs_nearest_c": nearest-273.15,
        "gfs_bilinear_c": (temp*weights).sum(axis=1)-273.15, "land_c": land_temp-273.15,
        "gfs_elevation_m": (terrain*weights).sum(axis=1), "land_elevation_m": land_height,
        "gfs_land_weight": (land*weights).sum(axis=1), "land_fallback_km": fallback_dist})
    for name in ("u", "v", "rh"):
        values, w, _ = corners_and_weights(fields[name], lat, lon)
        sampled[f"gfs_{name}"] = (values*w).sum(axis=1)
    if not np.isfinite(sampled.select_dtypes("number")).all().all():
        raise ValueError("Nonfinite forecast sample")
    return sampled


def get_gfs(day, stations, cache):
    url = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{day:%Y%m%d}/00/atmos/gfs.t00z.pgrb2.0p25.f024"
    body, receipt = read_url(url+".idx", cache)
    lines = body.decode("ascii").splitlines()
    sources, fields = [receipt], {}
    for name, (label, short, units) in FIELDS.items():
        body, receipt = read_url(url, cache, field_range(lines, label))
        fields[name] = decode_global(body, day, short, units)
        sources.append(receipt)
    return sample_forecast(fields, stations), sources


def get_hrrr(day, stations, cache):
    url = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{day:%Y%m%d}/conus/hrrr.t00z.wrfsfcf24.grib2"
    body, meta = read_url(url+".idx", cache)
    offsets = field_range(body.decode().splitlines(), ":TMP:2 m above ground:")
    body, receipt = read_url(url, cache, offsets)
    with NATIVE_LOCK:
        message = ec.codes_new_from_message(body)
        try:
            validate_time(message, day)
            if (ec.codes_get(message, "shortName"), ec.codes_get(message, "units"), ec.codes_get(message, "gridType")) != ("2t", "K", "lambert"):
                raise ValueError("Unexpected HRRR temperature/grid")
            rows = []
            for s in stations.itertuples():
                nearest = min(ec.codes_grib_find_nearest(message, s.lat, s.lon % 360), key=lambda x:x["distance"])
                rows.append({"station": s.station, "hrrr_c": nearest["value"]-273.15, "hrrr_distance_km": nearest["distance"]})
        finally:
            ec.codes_release(message)
    return pd.DataFrame(rows), [meta, receipt]


def get_mos(day, stations, cache):
    rows, receipts = [], []
    names = list(stations.station)
    for offset in (0, 6):
        params = [("station", "K"+s) for s in names[offset:offset+6]]
        params += [("runtime", f"{day.isoformat()}T00:00:00Z"), ("model", "GFS")]
        url = "https://mesonet.agron.iastate.edu/api/1/mos.json?" + urlencode(params)
        try:
            body, receipt = read_url(url, cache)
        except HTTPError as e:
            if e.code == 404:
                receipts.append({"url": url, "http_status": 404})
                continue
            raise
        receipts.append(receipt)
        d = pd.DataFrame(json.loads(body)["data"])
        if d.empty:
            continue
        runtime = pd.to_datetime(d["runtime_utc"], utc=True)
        valid = pd.to_datetime(d["ftime_utc"], utc=True)
        target = pd.Timestamp(day, tz="UTC")
        d = d.loc[(runtime == target) & (valid == target+pd.Timedelta(hours=24)) & d.model.eq("GFS")].copy()
        d["mos_c"] = (pd.to_numeric(d["tmp"], errors="coerce").replace({999:np.nan, -999:np.nan})-32)*5/9
        d["station"] = d.station.str.removeprefix("K")
        rows.extend(d[["station", "mos_c"]].to_dict("records"))
    frame = pd.DataFrame(rows, columns=["station", "mos_c"])
    if frame.station.duplicated().any():
        raise ValueError("Duplicate MOS station/valid time")
    return frame, receipts


def observations(windows, cache):
    frames, receipts = [], []
    for first, last in windows.values():
        start, stop = date.fromisoformat(first)-timedelta(days=1), date.fromisoformat(last)+timedelta(days=2)
        params = [("station", s) for s in GROUP]
        params += [("network", "CA_ASOS"), ("data", "tmpc"), ("tz", "Etc/UTC"),
            ("format", "onlycomma"), ("latlon", "yes"), ("elev", "yes"), ("missing", "empty"), ("report_type", 3),
            ("sts", start.isoformat()+"T00:00:00Z"), ("ets", stop.isoformat()+"T00:00:00Z")]
        url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?"+urlencode(params)
        body, receipt = read_url(url, cache)
        frame = pd.read_csv(BytesIO(body), comment="#", na_values=["M", "null"])
        required = ["station", "valid", "lat", "lon", "elevation", "tmpc"]
        if not set(required) <= set(frame):
            raise ValueError("IEM columns changed")
        frames.append(frame[required]); receipts.append(receipt)
    raw = pd.concat(frames).drop_duplicates().reset_index(drop=True)
    stations = raw[["station", "lat", "lon", "elevation"]].dropna().drop_duplicates().rename(columns={"elevation":"station_elevation_m"}).sort_values("station").reset_index(drop=True)
    if stations.station.duplicated().any() or set(stations.station) != set(GROUP):
        raise ValueError("Inconsistent or missing station metadata")
    stations["group"] = stations.station.map(GROUP)
    raw["obs_time_utc"] = pd.to_datetime(raw.valid, utc=True)
    raw["valid_utc"] = raw.obs_time_utc.dt.round("h")
    raw["obs_offset_min"] = (raw.obs_time_utc-raw.valid_utc).dt.total_seconds()/60
    raw["obs_c"] = pd.to_numeric(raw.tmpc, errors="coerce")
    raw = raw.loc[raw.obs_offset_min.abs().le(10) & np.isfinite(raw.obs_c)].copy()
    if raw.groupby(["station", "obs_time_utc"]).obs_c.nunique().gt(1).any():
        raise ValueError("Conflicting duplicate observations")
    raw = raw.sort_values(["obs_offset_min", "obs_time_utc"], key=lambda x:x.abs() if x.name=="obs_offset_min" else x)
    cols = ["station", "valid_utc", "obs_time_utc", "obs_offset_min", "obs_c"]
    matched = raw.drop_duplicates(["station", "valid_utc"])[cols]
    previous = raw.loc[raw.obs_offset_min.le(0)].drop_duplicates(["station", "valid_utc"])[cols].rename(columns={
        "valid_utc":"init_utc", "obs_time_utc":"persistence_obs_time_utc", "obs_offset_min":"persistence_offset_min", "obs_c":"persistence_c"})
    return stations, matched, previous, receipts


def collect(windows, cache, workers=4, external=True):
    stations, obs, persistence, sources = observations(windows, cache)
    days = {d.date():split for split,w in windows.items() for d in pd.date_range(*w)}
    frames, failures = [], []
    def one(day):
        frame, receipts = get_gfs(day, stations, cache)
        if external and days[day] != "train":
            # Fetch GFS/HRRR concurrently across dates; the IEM limiter governs MOS.
            hrrr, source = get_hrrr(day, stations, cache)
            frame = frame.merge(hrrr, on="station", how="left", validate="one_to_one"); receipts += source
            mos, source = get_mos(day, stations, cache)
            frame = frame.merge(mos, on="station", how="left", validate="one_to_one"); receipts += source
        else:
            frame["hrrr_c"], frame["mos_c"] = np.nan, np.nan
        frame["init_utc"] = pd.Timestamp(day, tz="UTC")
        frame["valid_utc"] = frame.init_utc + pd.Timedelta(hours=24)
        frame["local_date"], frame["split"] = str(day), days[day]
        return frame, receipts
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(one, day):day for day in days}
        for n, task in enumerate(as_completed(tasks), 1):
            try:
                frame, receipts = task.result(); frames.append(frame); sources += receipts
            except Exception as error:
                failures.append({"day":str(tasks[task]), "error":repr(error)})
            if n % 10 == 0 or n == len(tasks):
                print(f"Forecast dates {n}/{len(tasks)}; failures {len(failures)}; network {NETWORK['bytes']/1e6:.1f} MB", flush=True)
    if failures:
        write_json(cache.parent/"download-failures.json", failures)
        raise RuntimeError(f"{len(failures)} dates failed; inspect download-failures.json and rerun")
    joined = pd.concat(frames).merge(stations, on="station", validate="many_to_one").merge(obs, on=["station", "valid_utc"], how="left", validate="one_to_one").merge(persistence, on=["station", "init_utc"], how="left", validate="one_to_one").sort_values(["local_date", "station"]).reset_index(drop=True)
    assert len(joined) == len(days)*8
    assert joined.valid_utc.dt.tz_convert("America/Los_Angeles").dt.hour.eq(17).all()
    assert joined.obs_c.dropna().between(-20,55).all()
    assert (joined.persistence_obs_time_utc.dropna() <= joined.loc[joined.persistence_obs_time_utc.notna(), "init_utc"]).all()
    coverage = joined.groupby(["split", "station"]).agg(expected=("station","size"), matched=("obs_c","count"), persistence=("persistence_c","count"), mos=("mos_c","count"), hrrr=("hrrr_c","count")).reset_index()
    coverage["share"] = coverage.matched/coverage.expected
    if coverage.share.min() < 0.8:
        raise ValueError("Coverage below frozen 80% threshold; do not silently publish")
    return joined, coverage, stations, sources


def feature_matrix(frame):
    coastal = 1-frame.gfs_land_weight.to_numpy()
    numeric = frame[["gfs_bilinear_c", "gfs_u", "gfs_v", "gfs_rh"]].to_numpy()
    interaction = numeric[:, [1,2,0]]*coastal[:,None]
    sites = np.stack([frame.station.eq(s).to_numpy().astype(float) for s in sorted(GROUP)], axis=1)
    return np.column_stack([sites, numeric, interaction])


def fit_models(frame):
    train = frame.loc[frame.split.eq("train") & frame.obs_c.notna()].copy()
    if train.empty or set(train.station) != set(GROUP):
        raise ValueError("Every station needs training observations")
    params = {"fit_split":"train", "fit_first":train.local_date.min(), "fit_last":train.local_date.max(), "fit_rows":len(train), "constants":{}}
    for source in ("gfs_bilinear_c", "land_c"):
        residual = train.obs_c-train[source]
        stats = pd.DataFrame({"station":train.station, "residual":residual}).groupby("station").residual.agg(["mean","median"])
        params["constants"][source] = stats.to_dict("index")
    params["climatology"] = train.groupby("station").obs_c.median().to_dict()
    x = feature_matrix(train); center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1
    design = np.column_stack([np.ones(len(x)), (x-center)/scale])
    target = (train.obs_c-train.gfs_bilinear_c).to_numpy()
    params["ridge"] = {"center":center.tolist(), "scale":scale.tolist(), "coefficients":{}}
    for alpha in (1,10,100):
        penalty = np.eye(design.shape[1])*alpha; penalty[0,0] = 0
        beta = np.linalg.solve(design.T@design+penalty, design.T@target)
        params["ridge"]["coefficients"][str(alpha)] = beta.tolist()
    return params


def training_hash(frame):
    rows = frame.loc[frame.split.eq("train")].sort_values(["local_date", "station"])
    return digest(rows.reindex(sorted(rows.columns), axis=1).to_csv(index=False).encode())


def predict(frame, params):
    frame = frame.copy()
    frame["fixed_elevation_c"] = frame.gfs_bilinear_c-6.5*(frame.station_elevation_m-frame.gfs_elevation_m)/1000
    for source, prefix in (("gfs_bilinear_c","bilinear"), ("land_c","land")):
        for stat in ("mean","median"):
            mapping = {s:d[stat] for s,d in params["constants"][source].items()}
            frame[f"{prefix}_{stat}_c"] = frame[source]+frame.station.map(mapping)
    frame["climatology_c"] = frame.station.map(params["climatology"])
    x = feature_matrix(frame)
    design = np.column_stack([np.ones(len(x)), (x-np.array(params["ridge"]["center"]))/np.array(params["ridge"]["scale"])])
    for alpha, coefficients in params["ridge"]["coefficients"].items():
        frame[f"ridge_{alpha}_c"] = frame.gfs_bilinear_c+design@np.array(coefficients)
    return frame


def summarize(frame, strata=("split",), methods=METHODS):
    rows = []
    for keys, group in frame.groupby(list(strata)):
        if not isinstance(keys, tuple): keys = (keys,)
        for method, column in methods.items():
            if column not in group: continue
            block = group.dropna(subset=["obs_c", column])
            if block.empty: continue
            error = block[column]-block.obs_c
            eq = error.abs().groupby(block.station).mean().mean()
            rows.append({**dict(zip(strata,keys)), "method":method, "n":len(block), "stations":block.station.nunique(), "mae_c":error.abs().mean(), "equal_station_mae_c":eq, "rmse_c":np.sqrt(np.mean(error**2)), "bias_c":error.mean()})
    return pd.DataFrame(rows)


def block_interval(frame, window, candidate, reference, block_days=7, repetitions=5000):
    rows = frame.dropna(subset=["obs_c", candidate, reference])
    if rows.empty: return (np.nan, np.nan, np.nan, 0)
    delta = (rows[candidate]-rows.obs_c).abs()-(rows[reference]-rows.obs_c).abs()
    days = pd.date_range(*window).strftime("%Y-%m-%d")
    by_day = delta.groupby(rows.local_date).agg(["sum","count"]).reindex(days, fill_value=0)
    if len(days) < 4*block_days:
        return float(delta.mean()), np.nan, np.nan, len(rows)
    rng = np.random.default_rng(20261127)
    n = len(days); nb = (n+block_days-1)//block_days
    starts = rng.integers(0,n-block_days+1,size=(repetitions,nb))
    draws = (starts[:,:,None]+np.arange(block_days)).reshape(repetitions,-1)[:,:n]
    counts = by_day["count"].to_numpy()[draws].sum(axis=1)
    values = by_day["sum"].to_numpy()[draws].sum(axis=1)[counts>0]/counts[counts>0]
    lo, hi = np.quantile(values,[0.025,0.975])
    return float(delta.mean()), float(lo), float(hi), len(rows)


def select_models(predictions, protocol):
    scores = summarize(predictions.loc[predictions.split.eq("validation")]).set_index("method")
    simple = min(protocol["simple_selection_candidates"], key=lambda m:(scores.loc[m,"mae_c"],m))
    ridge = min([m for m in METHODS if m.startswith("Flow ridge")], key=lambda m:(scores.loc[m,"mae_c"],m))
    return {"simple":simple, "ridge":ridge, "simple_validation_mae_c":float(scores.loc[simple,"mae_c"]), "ridge_validation_mae_c":float(scores.loc[ridge,"mae_c"])}


def export_results(predictions, coverage, stations, params, frozen, sources, windows, out, stage, elapsed):
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out/"predictions-and-missingness.csv", index=False)
    coverage.to_csv(out/"coverage.csv", index=False)
    stations.to_csv(out/"stations.csv", index=False)
    scored = predictions.loc[predictions.split.ne("train")]
    summarize(scored).to_csv(out/"scores.csv", index=False)
    summarize(scored,("split","station")).to_csv(out/"scores-by-station.csv", index=False)
    summarize(scored,("split","group")).to_csv(out/"scores-by-group.csv", index=False)
    comparisons = []
    references = ["Bilinear", frozen["selection"]["simple"], "GFS MOS", "HRRR nearest"]
    pairs = [(m,r) for r in references for m in METHODS if m!=r]
    for split, block in scored.groupby("split"):
        for candidate, reference in dict.fromkeys(pairs):
            for length in (3,7,14):
                delta, lo, hi, n = block_interval(block, windows[split], METHODS[candidate], METHODS[reference], length)
                if n: comparisons.append({"split":split,"candidate":candidate,"reference":reference,"block_days":length,"n":n,"delta_mae_c":delta,"ci_lower_c":lo,"ci_upper_c":hi})
    pd.DataFrame(comparisons).to_csv(out/"paired-comparisons.csv", index=False)
    # External baselines are also compared on a common cohort, with denominators explicit.
    common = scored.dropna(subset=["obs_c","mos_c","hrrr_c"])
    summarize(common).to_csv(out/"scores-common-external.csv", index=False)
    for split in windows:
        folder=out/"data"; folder.mkdir(exist_ok=True)
        predictions.loc[predictions.split.eq(split)&predictions.obs_c.notna()].to_csv(folder/f"{split}.csv",index=False)
    write_json(out/"fitted-parameters.json", params)
    write_json(out/"frozen-selection.json", frozen)
    manifest = {"stage":stage,"completed_utc":utc_now(),"elapsed_seconds":round(elapsed,2),"windows":windows,
        "protocol_sha256":digest((ROOT/"benchmark-protocol.json").read_bytes()), "code_sha256":digest(Path(__file__).read_bytes()),
        "python":platform.python_version(),"platform":platform.platform(),"native_eccodes":ec.codes_get_api_version(),
        "packages":{p:version(p) for p in ("eccodes","numpy","pandas","matplotlib")},
        "network":dict(NETWORK),"source_receipts":sources,"expected_rows":len(predictions),"matched_rows":int(predictions.obs_c.notna().sum()),
        "decoder_fix":"One module-wide reentrant lock around every native ecCodes handle lifetime; parallel HTTP downloads remain enabled."}
    write_json(out/"manifest.json",manifest)
    print(summarize(scored).round(4).to_string(index=False),flush=True)
    return manifest


def run(stage="smoke", work=None, workers=4, external=True):
    work = Path(work) if work else ROOT/"benchmark-results"
    cache=work/"raw-cache"; cache.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((ROOT/"benchmark-protocol.json").read_text())
    windows=dict(protocol["windows"])
    if stage=="smoke":
        windows={"train":["2024-07-14","2024-07-16"],"validation":["2024-09-14","2024-09-16"],"test":["2024-09-20","2024-09-22"]}
    if stage=="develop": windows.pop("test")
    frozen_path=work/"frozen-design.json"
    if stage=="release":
        frozen=json.loads(frozen_path.read_text())
        if frozen["code_sha256"]!=digest(Path(__file__).read_bytes()) or frozen["protocol_sha256"]!=digest((ROOT/"benchmark-protocol.json").read_bytes()):
            raise ValueError("Code or protocol changed after development freeze; review before test execution")
    start=time.monotonic()
    joined,coverage,stations,sources=collect(windows,cache,workers,external)
    if stage=="release":
        params=json.loads((work/"develop/fitted-parameters.json").read_text())
        # Prevent data or fitting changes from silently modifying the frozen training set.
        train_hash=training_hash(joined)
        if train_hash != frozen["training_data_sha256"]:
            raise ValueError("Training input rows changed after freeze")
        if digest(json.dumps(params,sort_keys=True).encode()) != frozen["parameters_sha256"]:
            raise ValueError("Fitted parameters changed after freeze")
    else:
        params=fit_models(joined)
    predictions=predict(joined,params)
    if stage!="release":
        frozen={"frozen_utc":utc_now(),"selection":select_models(predictions,protocol),"code_sha256":digest(Path(__file__).read_bytes()),
            "protocol_sha256":digest((ROOT/"benchmark-protocol.json").read_bytes()),
            "training_data_sha256":training_hash(joined),
            "parameters_sha256":digest(json.dumps(params,sort_keys=True).encode()),
            "test_results_opened":False,"stage":stage}
        if stage=="develop": write_json(frozen_path,frozen)
    out=work/stage
    export_results(predictions,coverage,stations,params,frozen,sources,windows,out,stage,time.monotonic()-start)
    return predictions


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["smoke","develop","release"],default="smoke")
    parser.add_argument("--work",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--no-external",action="store_true",help="For isolated smoke checks only")
    args=parser.parse_args()
    if args.no_external and args.stage!="smoke": parser.error("Full benchmark includes external comparators")
    run(args.stage,args.work,args.workers,not args.no_external)
