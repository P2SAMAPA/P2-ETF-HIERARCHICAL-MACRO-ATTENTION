"""
fred.py  —  macro series dated by the day they became PUBLIC, not the period they describe.

For every series FRED is asked for the INITIAL RELEASE of each observation (output_type=4 over the full real-time period); each row then carries `realtime_start` = the day that value was first published.
That day is the availability date when it is plausible (observation date <= first release <= observation date + max_lag). Otherwise (ALFRED archive artefacts: observations that pre-date the vintage archive show the archive's
first day) the value is assumed public `fixed_lag` calendar days after the observation date: a conservative lag per series (config.FRED_SERIES).
The transformed series (log, 12-month change, 4-week average of the log) is computed on the observation dates, using initial-release values, and a value is attached to the availability date of its newest observation.
known_table() then gives, for every trading day, the latest value that was public ON THAT DAY (forward-filled from its release day). Nothing in a day's row ever comes from a later release (tested).
"""

import time
import logging
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple

import config

log = logging.getLogger("fred")
URL = "https://api.stlouisfed.org/fred/series/observations"


def fetch_series(series_id: str, api_key: str, start: str = None, session=None, retries: int = 3) -> pd.DataFrame:
    """One series' initial releases: DataFrame[date, value, release] (release = realtime_start, NaT if FRED did not give one)."""
    import requests
    get = (session or requests).get
    params = {"series_id": series_id, "api_key": api_key, "file_type": "json", "observation_start": start or config.FRED_START,
              "realtime_start": "1776-07-04", "realtime_end": "9999-12-31", "output_type": 4}
    last = None
    for a in range(retries):
        try:
            r = get(URL, params=params, timeout=40)
            if r.status_code == 429:
                time.sleep(2.0 * (a + 1)); continue
            if r.status_code != 200:
                last = "HTTP %s: %s" % (r.status_code, str(r.text)[:120]); break
            obs = r.json().get("observations", [])
            df = pd.DataFrame(obs)
            if df.empty:
                last = "no observations"; break
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df["value"] = pd.to_numeric(df["value"], errors="coerce")                       # FRED marks missing values with "."
            df["release"] = pd.to_datetime(df.get("realtime_start"), errors="coerce")
            return df[["date", "value", "release"]].dropna(subset=["date", "value"]).sort_values("date").reset_index(drop=True)
        except Exception as e:                                                               # network / JSON problems: retry, then report
            last = "%s: %s" % (type(e).__name__, str(e)[:120]); time.sleep(1.0)
    raise RuntimeError("FRED %s failed: %s" % (series_id, last))


def availability(df: pd.DataFrame, spec: Dict, use_release: bool = True) -> Tuple[pd.Series, Dict]:
    """The day each observation became public. use_release=False dates every value by its observation date + fixed_lag only (the 'no first-release dates' fallback)."""
    obs = df["date"]
    fixed = obs + pd.to_timedelta(spec["fixed_lag"], unit="D")
    if not use_release or "release" not in df or df["release"].isna().all():
        return fixed, {"from_first_release": 0, "from_fixed_lag": int(len(df))}
    rel = df["release"]
    ok = rel.notna() & (rel >= obs) & (rel <= obs + pd.to_timedelta(spec["max_lag"], unit="D"))
    avail = fixed.where(~ok, rel)
    return avail, {"from_first_release": int(ok.sum()), "from_fixed_lag": int((~ok).sum())}


def transform(df: pd.DataFrame, kind: str) -> pd.Series:
    """The transformed series on the observation dates (initial-release values)."""
    s = df.set_index("date")["value"].astype(float)
    s = s[~s.index.duplicated(keep="last")]
    if kind == "level":
        return s
    if kind == "log":
        return np.log(s.clip(lower=1e-9))
    if kind == "yoy":                                                                      # 12-month log change of a monthly series
        return np.log(s.clip(lower=1e-9)).diff(12)
    if kind == "ma4log":                                                                   # log of the 4-week average of a weekly series
        return np.log(s.rolling(4, min_periods=4).mean().clip(lower=1e-9))
    raise ValueError("unknown transform " + kind)


def to_known_series(df: pd.DataFrame, spec: Dict, use_release: bool = True) -> Tuple[pd.Series, Dict]:
    """A series indexed by AVAILABILITY date holding the transformed value of the newest observation public on that day."""
    avail, info = availability(df, spec, use_release)
    tr = transform(df, spec["transform"])
    d = pd.DataFrame({"date": df["date"].values, "avail": avail.values})
    d["v"] = d["date"].map(tr)
    d = d.dropna(subset=["v"]).sort_values(["avail", "date"])
    d = d.drop_duplicates("avail", keep="last")                                            # several observations published together: the newest wins
    return pd.Series(d["v"].values, index=pd.DatetimeIndex(d["avail"].values)), info


def known_table(series_by_name: Dict[str, pd.Series], dates: pd.DatetimeIndex) -> pd.DataFrame:
    """For every trading day, the latest value public on that day (a value is carried forward from its availability day)."""
    cols = {}
    for name, s in series_by_name.items():
        s = s[~s.index.duplicated(keep="last")].sort_index()
        both = s.reindex(s.index.union(dates)).ffill()
        cols[name] = both.reindex(dates)
    return pd.DataFrame(cols, index=dates)


def load_fred(dates: pd.DatetimeIndex, api_key: Optional[str] = None, specs: Optional[Dict] = None, fetch=fetch_series) -> Tuple[pd.DataFrame, Dict]:
    """-> (as-known table (len(dates) x series), status per series). A series that cannot be fetched is skipped and reported; with no key nothing is fetched."""
    api_key = api_key if api_key is not None else config.FRED_API_KEY
    specs = config.FRED_SERIES if specs is None else specs
    status, known = {}, {}
    if not api_key:
        return pd.DataFrame(index=dates), {"_all": {"ok": False, "reason": "no FRED_API_KEY: macro layer uses only the master-data series"}}
    for sid, spec in specs.items():
        try:
            df = fetch(sid, api_key, config.FRED_START)
            s, info = to_known_series(df, spec)
            known[spec["name"]] = s
            status[sid] = dict({"ok": True, "name": spec["name"], "observations": int(len(df)), "first_public": str(s.index.min().date()), "last_public": str(s.index.max().date()),
                                "last_observation": str(df["date"].max().date())}, **info)
        except Exception as e:
            status[sid] = {"ok": False, "name": spec["name"], "reason": str(e)[:200]}
            log.warning("FRED %s skipped: %s", sid, e)
    return known_table(known, dates), status


CODE_VERSION = "2026-12-19.1"      # a LITERAL in every module: a file from another release is named by trainer.py
