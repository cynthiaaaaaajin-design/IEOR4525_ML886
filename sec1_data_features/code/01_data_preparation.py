# Exported from 01_data_preparation.ipynb; run from the restored workspace root.
# %%
from pathlib import Path

PROJECT_DIR = next((p for p in [Path.cwd(), *Path.cwd().parents]
                    if (p / "01_data_preparation.ipynb").is_file()
                    and (p / "02_feature_engineering.ipynb").is_file()), None)
if PROJECT_DIR is None:
    raise FileNotFoundError("Clone the repository and run from its folder; both notebooks must be present.")
DATA_DIR = PROJECT_DIR / "nyc_taxi_data_v2"
RAW_DIR = DATA_DIR / "raw"
MONTHLY_DIR = DATA_DIR / "monthly"
STUDY_START_MONTH = "2023-01"
END_MONTH = "2024-12"
HISTORY_START_MONTH = "2022-12"
SERVICES = ["yellow", "green", "fhvhv"]
KEEP_RAW_FILES = False
MAX_TRIP_MINUTES = 180
NOAA_STATION = "72505394728"  # NY CITY CENTRAL PARK, KNYC
LOCAL_TIMEZONE = "America/New_York"


# %%
import hashlib
import json
import os
import shutil
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import duckdb

for directory in [DATA_DIR, RAW_DIR, MONTHLY_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
first = pd.Period(HISTORY_START_MONTH, "M").start_time
study_first = pd.Period(STUDY_START_MONTH, "M").start_time
last_excl = (pd.Period(END_MONTH, "M") + 1).start_time
if first > study_first - pd.Timedelta(hours=672) or study_first >= last_excl:
    raise ValueError("Provide at least 672 hours of pre-study history and a valid study range.")
MONTHS = [str(m) for m in pd.period_range(HISTORY_START_MONTH, END_MONTH, freq="M")]
SPECS = {
    "yellow": {"pu": "tpep_pickup_datetime", "do": "tpep_dropoff_datetime", "dist": "trip_distance"},
    "green": {"pu": "lpep_pickup_datetime", "do": "lpep_dropoff_datetime", "dist": "trip_distance"},
    "fhvhv": {"pu": "pickup_datetime", "do": "dropoff_datetime", "dist": "trip_miles"}
}
if not SERVICES or not set(SERVICES).issubset(SPECS) or len(SERVICES) != len(set(SERVICES)):
    raise ValueError("Use unique service names from yellow, green, fhvhv.")

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"

def download(url, dest, retries=3):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        tmp = dest.with_name(dest.name + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "IEOR4525-course-project/1.0"})
            with urllib.request.urlopen(req, timeout=120) as response, tmp.open("wb") as out:
                expected = response.headers.get("Content-Length")
                final_url = response.url
                modified = response.headers.get("Last-Modified")
                shutil.copyfileobj(response, out, length=8 * 1024 * 1024)
            if expected is not None and tmp.stat().st_size != int(expected):
                raise IOError("Incomplete download")
            os.replace(tmp, dest)
            return {"url": url, "resolved_url": final_url, "bytes": dest.stat().st_size,
                    "sha256": file_hash(dest), "last_modified": modified,
                    "downloaded_at_utc": datetime.now(timezone.utc).isoformat()}
        except Exception:
            if tmp.exists(): tmp.unlink()
            if attempt == retries - 1: raise
            time.sleep(2 ** attempt)

con = duckdb.connect()
con.execute("SET memory_limit='4GB'").fetchall()
print(f"Study: {STUDY_START_MONTH} to {END_MONTH}; history begins {HISTORY_START_MONTH}")
print(f"Downloads: {len(MONTHS)} months x {len(SERVICES)} services")
print("Output folder:", DATA_DIR)


# %%
import shapefile
from shapely.geometry import shape
from shapely.ops import unary_union, transform
from pyproj import CRS, Transformer

LOOKUP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
SHAPE_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
lookup_path = RAW_DIR / "taxi_zone_lookup.csv"
shape_path = RAW_DIR / "taxi_zones.zip"
zone_sources = [download(LOOKUP_URL, lookup_path), download(SHAPE_URL, shape_path)]
lookup = pd.read_csv(lookup_path)
shape_dir = RAW_DIR / "taxi_zones"
shape_dir.mkdir(exist_ok=True)
with zipfile.ZipFile(shape_path) as archive:
    for member in archive.infolist():
        target = (shape_dir / member.filename).resolve()
        if shape_dir.resolve() not in target.parents and target != shape_dir.resolve():
            raise ValueError("Unsafe path in boundary ZIP")
    archive.extractall(shape_dir)
shp = next(shape_dir.rglob("*.shp"))
source_crs = CRS.from_wkt(shp.with_suffix(".prj").read_text())
to_feet = Transformer.from_crs(source_crs, 2263, always_xy=True).transform
to_lonlat = Transformer.from_crs(2263, 4326, always_xy=True).transform
geoms = {}
with shapefile.Reader(str(shp)) as reader:
    fields = [f[0] for f in reader.fields[1:]]
    for item in reader.iterShapeRecords():
        row = dict(zip(fields, item.record))
        z = int(row["LocationID"])
        if 1 <= z <= 263:
            geoms.setdefault(z, []).append(transform(to_feet, shape(item.shape.__geo_interface__)))
geoms = {z: unary_union(parts) for z, parts in geoms.items()}
centroids = {z: geom.centroid for z, geom in geoms.items()}
centers = []
for z, centroid in centroids.items():
    lon, lat = to_lonlat(centroid.x, centroid.y)
    centers.append({"LocationID": z, "centroid_lat": lat, "centroid_lon": lon})
zones = lookup[lookup.LocationID.between(1, 263)].merge(pd.DataFrame(centers), on="LocationID", validate="one_to_one")
if len(zones) != 263 or zones.isna().any().any(): raise ValueError("Invalid zone lookup")
zones.to_csv(DATA_DIR / "zones.csv", index=False)
buffered = {z: geom.buffer(50) for z, geom in geoms.items()}
pairs = {(z, other) for z, geom in buffered.items() for other, other_geom in geoms.items()
         if z != other and geom.intersects(other_geom)}
isolated = sorted(set(geoms) - {z for z, _ in pairs})
for z in isolated:
    closest = sorted((other for other in geoms if other != z), key=lambda other: centroids[z].distance(centroids[other]))[:3]
    pairs.update((z, other) for other in closest)
nbrs = pd.DataFrame(sorted(pairs), columns=["zone", "neighbor"])
nbrs.to_csv(DATA_DIR / "zone_neighbors.csv", index=False)
print("Zones:", len(zones), "neighbor pairs:", len(nbrs), "isolated fallback:", isolated)


# %%
def aggregation_sql(svc, src, output, start, end):
    s = SPECS[svc]
    valid = f"do_dt > pu_dt AND do_dt <= pu_dt + INTERVAL {int(MAX_TRIP_MINUTES)} MINUTE"
    return f"""
    COPY (
      WITH t AS (
        SELECT CAST({s['pu']} AS TIMESTAMP) AS pu_dt,
               CAST({s['do']} AS TIMESTAMP) AS do_dt,
               TRY_CAST(PULocationID AS INTEGER) AS pu_zone,
               TRY_CAST(DOLocationID AS INTEGER) AS do_zone
        FROM read_parquet({sql_string(src)})
        WHERE {s['pu']} >= TIMESTAMP {sql_string(start)} AND {s['pu']} < TIMESTAMP {sql_string(end)}
      ), p AS (
        SELECT pu_zone AS zone, date_trunc('hour', pu_dt) AS hour,
               COUNT(*) AS pickups, 0::BIGINT AS dropoffs,
               0.0::DOUBLE AS completed_sum_dur_min, 0::BIGINT AS completed_n_dur
        FROM t WHERE pu_zone BETWEEN 1 AND 263 GROUP BY 1,2
      ), d AS (
        SELECT do_zone AS zone, date_trunc('hour', do_dt) AS hour,
               0::BIGINT AS pickups, COUNT(*) AS dropoffs,
               SUM(date_diff('second', pu_dt, do_dt) / 60.0) AS completed_sum_dur_min,
               COUNT(*) AS completed_n_dur
        FROM t WHERE do_zone BETWEEN 1 AND 263 AND {valid} GROUP BY 1,2
      )
      SELECT {sql_string(svc)} AS service, * FROM p
      UNION ALL SELECT {sql_string(svc)} AS service, * FROM d
    ) TO {sql_string(output)} (FORMAT PARQUET, COMPRESSION ZSTD)
    """

def process_month(svc, ym):
    url = f"https://d37ci6vzurychx.cloudfront.net/trip-data/{svc}_tripdata_{ym}.parquet"
    raw = RAW_DIR / f"{svc}_tripdata_{ym}.parquet"
    output = MONTHLY_DIR / f"{svc}_{ym}.parquet"
    meta_path = MONTHLY_DIR / f"{svc}_{ym}.json"
    start = pd.Period(ym, 'M').start_time
    end = (pd.Period(ym, 'M') + 1).start_time
    sql = aggregation_sql(svc, raw, output.with_suffix('.tmp.parquet'), start, end)
    signature = hashlib.sha256(sql.encode()).hexdigest()
    expected_columns = ['service','zone','hour','pickups','dropoffs','completed_sum_dur_min','completed_n_dur']
    if output.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        if (meta.get('signature') == signature and file_hash(output) == meta.get('aggregate_sha256')
                and pq.ParquetFile(output).schema_arrow.names == expected_columns
                and (not KEEP_RAW_FILES or (raw.is_file() and file_hash(raw) == meta['source']['sha256']))):
            print('Cached:', svc, ym)
            return meta
    source = download(url, raw)
    schema = pq.ParquetFile(raw).schema_arrow.names
    spec = SPECS[svc]
    required = {spec['pu'],spec['do'],'PULocationID','DOLocationID'}
    if not required.issubset(schema): raise ValueError(f"Missing raw columns in {raw.name}")
    tmp = output.with_suffix('.tmp.parquet')
    con.execute(sql).fetchall()
    if pq.ParquetFile(tmp).schema_arrow.names != expected_columns: raise ValueError('Wrong aggregate schema')
    invalid = con.execute(f"""SELECT COUNT(*) FROM read_parquet({sql_string(raw)})
        WHERE {spec['pu']} >= TIMESTAMP {sql_string(start)} AND {spec['pu']} < TIMESTAMP {sql_string(end)}
        AND ({spec['do']} IS NULL OR {spec['do']} <= {spec['pu']}
             OR {spec['do']} > {spec['pu']} + INTERVAL {int(MAX_TRIP_MINUTES)} MINUTE)""").fetchall()[0][0]
    os.replace(tmp, output)
    meta = {'service':svc,'month':ym,'signature':signature,'source':source,
            'raw_rows':pq.ParquetFile(raw).metadata.num_rows,'invalid_duration_rows':invalid,
            'aggregate_sha256':file_hash(output),'aggregate_rows':pq.ParquetFile(output).metadata.num_rows}
    meta_path.write_text(json.dumps(meta, indent=2))
    if not KEEP_RAW_FILES: raw.unlink()
    print('Completed:', svc, ym, 'raw rows:', f"{meta['raw_rows']:,}", 'invalid durations:', invalid)
    return meta

monthly_manifest = []
for svc in SERVICES:
    for ym in MONTHS:
        monthly_manifest.append(process_month(svc, ym))
if len(monthly_manifest) != len(SERVICES) * len(MONTHS): raise AssertionError('Missing monthly input')


# %%
monthly_files = [str(MONTHLY_DIR / f"{svc}_{ym}.parquet") for svc in SERVICES for ym in MONTHS]
sql_files = '[' + ','.join(sql_string(f) for f in monthly_files) + ']'
con.execute(f'CREATE OR REPLACE VIEW monthly_aggregates AS SELECT * FROM read_parquet({sql_files})').fetchall()
con.execute("""CREATE OR REPLACE TABLE agg AS
 SELECT service,zone,hour,SUM(pickups)::BIGINT AS pickups,SUM(dropoffs)::BIGINT AS dropoffs,
        SUM(completed_sum_dur_min)/NULLIF(SUM(completed_n_dur),0) AS completed_avg_dur_min,
        SUM(completed_n_dur)::BIGINT AS completed_n_dur
 FROM monthly_aggregates GROUP BY service,zone,hour""").fetchall()
hours = pd.date_range(first,last_excl,freq='h',inclusive='left')
valid = ~hours.tz_localize(LOCAL_TIMEZONE, ambiguous='NaT', nonexistent='NaT').isna()
hours_df = pd.DataFrame({'hour':hours,'is_valid_local_hour':valid})
con.register('hours_df',hours_df);con.register('zones_df',zones)
con.execute("""CREATE OR REPLACE TABLE grid AS
 SELECT z.LocationID AS zone,z.Borough AS borough,h.hour,h.is_valid_local_hour
 FROM zones_df z CROSS JOIN hours_df h""").fetchall()
cols=[];joins=[]
for i,svc in enumerate(SERVICES):
    alias=f'a{i}'
    cols += [f'COALESCE({alias}.pickups,0)::INTEGER AS {svc}_pickups',
             f'COALESCE({alias}.dropoffs,0)::INTEGER AS {svc}_dropoffs',
             f'{alias}.completed_avg_dur_min AS {svc}_completed_avg_dur_min',
             f'COALESCE({alias}.completed_n_dur,0)::INTEGER AS {svc}_completed_n_dur']
    joins.append(f"LEFT JOIN (SELECT * FROM agg WHERE service={sql_string(svc)}) {alias} ON {alias}.zone=g.zone AND {alias}.hour=g.hour")
panel_path=DATA_DIR/'zone_hour_panel.parquet'
tmp=DATA_DIR/'.zone_hour_panel.tmp.parquet'
con.execute(f"COPY (SELECT g.*, {', '.join(cols)} FROM grid g {' '.join(joins)} ORDER BY g.zone,g.hour) TO {sql_string(tmp)} (FORMAT PARQUET, COMPRESSION ZSTD)").fetchall()
expected=len(zones)*len(hours)
if pq.ParquetFile(tmp).metadata.num_rows != expected: raise AssertionError('Incomplete panel')
os.replace(tmp,panel_path)
print('Panel:',expected,'rows;',len(hours),'hours;',len(zones),'zones')
print('Invalid local hours:',[str(x) for x in hours[~valid]])


# %%
weather_frames=[];weather_sources=[]
GOOD_Q={'0','1','4','5'}
utc_first = first.tz_localize(LOCAL_TIMEZONE).tz_convert('UTC')
utc_last = last_excl.tz_localize(LOCAL_TIMEZONE).tz_convert('UTC')
# Include the following UTC year for the last local evening of December 31.
for year in range(utc_first.year, (utc_last-pd.Timedelta(seconds=1)).year+1):
    url=f'https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{NOAA_STATION}.csv'
    file=RAW_DIR/f'noaa_{NOAA_STATION}_{year}.csv'
    weather_sources.append(download(url,file))
    raw=pd.read_csv(file,dtype=str,low_memory=False)
    if not {'STATION','DATE','TMP','WND'}.issubset(raw.columns): raise ValueError('NOAA response is not observation CSV')
    if not raw.STATION.eq(NOAA_STATION).all(): raise ValueError('Unexpected weather station')
    obs=pd.DataFrame({'observed_at_utc':pd.to_datetime(raw.DATE,utc=True)})
    tmp=raw.TMP.str.split(',',expand=True)
    value=pd.to_numeric(tmp[0],errors='coerce')
    obs['temp_c']=(value/10).where(tmp[1].isin(GOOD_Q)&value.ne(9999))
    wnd=raw.WND.str.split(',',expand=True)
    speed=pd.to_numeric(wnd[3],errors='coerce')
    obs['wind_kmh']=(speed/10*3.6).where(wnd[4].isin(GOOD_Q)&speed.ne(9999))
    precip=pd.Series(np.nan,index=raw.index)
    for field in ['AA1','AA2','AA3','AA4']:
        if field not in raw: continue
        a=raw[field].str.split(',',expand=True)
        if len(a.columns)<4: continue
        depth=pd.to_numeric(a[1],errors='coerce')
        ok=a[0].eq('01')&depth.ne(9999)&a[3].isin(GOOD_Q)
        precip=precip.combine_first((depth/10).where(ok))
    obs['precip_mm_prev_hour']=precip
    obs['hour']=obs.observed_at_utc.dt.tz_convert(LOCAL_TIMEZONE).dt.tz_localize(None).dt.floor('h')
    obs=obs[(obs.hour>=first)&(obs.hour<last_excl)].sort_values('observed_at_utc')
    weather_frames.append(obs)
observations=pd.concat(weather_frames,ignore_index=True).sort_values('observed_at_utc')
weather=observations.groupby('hour')[['temp_c','wind_kmh','precip_mm_prev_hour']].last().reindex(hours)
# Never blend the two real fall hours or fabricate a spring hour.
weather.loc[~valid,:]=np.nan
for col in ['temp_c','wind_kmh']:
    weather[col]=weather[col].ffill(limit=2)
weather.loc[~valid,:]=np.nan
weather=weather.rename_axis('hour').reset_index()
weather.to_csv(DATA_DIR/'weather_hourly.csv',index=False)
observations.to_parquet(DATA_DIR/'weather_observations.parquet',index=False,compression='zstd')
from pandas.tseries.holiday import USFederalHolidayCalendar
calendar=USFederalHolidayCalendar()
observed=calendar.holidays(first,last_excl-pd.Timedelta(days=1),return_name=True)
from copy import deepcopy
actual_calendar=USFederalHolidayCalendar()
actual_calendar.rules=deepcopy(actual_calendar.rules)
for rule in actual_calendar.rules: rule.observance=None
actual=actual_calendar.holidays(first,last_excl-pd.Timedelta(days=1),return_name=True)
holidays=pd.concat([observed.rename('holiday'),actual.rename('holiday')]).rename_axis('date').reset_index().drop_duplicates().sort_values('date')
holidays.to_csv(DATA_DIR/'holidays.csv',index=False)
print('Weather missing shares (retained, not filled from future):')
print(weather.isna().mean().to_string())
print('Holiday date/name pairs:',len(holidays))


# %%
panel=pq.read_table(panel_path).to_pandas()
if panel.duplicated(['zone','hour']).any(): raise AssertionError('Duplicate panel keys')
if len(panel)!=len(zones)*len(hours): raise AssertionError('Wrong panel size')
for svc in SERVICES:
    count_cols=[f'{svc}_pickups',f'{svc}_dropoffs',f'{svc}_completed_n_dur']
    if panel[count_cols].isna().any().any() or (panel[count_cols]<0).any().any(): raise AssertionError('Invalid counts')
    if not panel[f'{svc}_dropoffs'].equals(panel[f'{svc}_completed_n_dur']): raise AssertionError('Completed-trip weights disagree')
manifest={
 'schema_version':2,'study_start':str(study_first),'study_end_exclusive':str(last_excl),
 'history_start':str(first),'services':SERVICES,'panel_rows':len(panel),'panel_columns':list(panel.columns),
 'requested_months':MONTHS,'monthly':monthly_manifest,'zone_sources':zone_sources,
 'timezone':LOCAL_TIMEZONE,'dst_policy':'Naive local-clock grid; exclude ambiguous/nonexistent targets and affected histories downstream.',
 'trip_filter':{'pickup':'Valid pickup month and zone 1..263','dropoff':f'Positive duration <= {MAX_TRIP_MINUTES} minutes; valid destination zone'},
 'duration_definition':'Completed trips by destination zone and actual drop-off hour; valid-trip count weights.',
 'weather':{'provider':'NOAA Global Hourly ISD surface observations','station':NOAA_STATION,
            'sources':weather_sources,'predictor_lag_hours':1,
            'availability_assumption':'Observation reports from a completed hour accessible by the next hour; archive does not establish live release latency or revisions.',
            'missing_policy':'Temp/wind forward-fill up to 2 slots; precipitation never filled; invalid DST slots missing.'},
 'neighbor_policy':'50-foot boundary buffer plus 3-nearest-centroid fallback for isolated zones.',
 'holiday_policy':'Actual and observed US federal dates.',
 'panel_sha256':file_hash(panel_path),'validation':'passed'
}
(DATA_DIR/'data_prep_manifest.json').write_text(json.dumps(manifest,indent=2))
print('PASS: data preparation validation completed.')
print('Use 02_feature_engineering.ipynb next. Existing nyc_taxi_data/ and features/ were not overwritten.')
display(panel.groupby(panel.hour.dt.to_period('M'))[[f'{s}_pickups' for s in SERVICES]].sum())
