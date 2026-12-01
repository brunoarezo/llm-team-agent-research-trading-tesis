import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_noche": (0.3, 3.0, "float"),
    "n_escala": (5, 40, "int"),
    "hold_max": (1, 5, "int"),
}


def _build_night_table(df):
    idx = df.index
    hour = idx.hour
    date = idx.normalize()

    work = pd.DataFrame(index=idx)
    work["_hour"] = hour
    work["_date"] = date
    work["_orig"] = idx
    work["close"] = df["close"].values
    work["high"] = df["high"].values
    work["low"] = df["low"].values
    work["volume"] = df["volume"].values

    mask12 = work["_hour"] == 12
    mask20 = work["_hour"] == 20

    bar12 = work[mask12].groupby("_date").first()
    bar20 = work[mask20].groupby("_date").first()

    bar12["_ok"] = (bar12["high"] > bar12["low"]) & (bar12["volume"] > 0)
    bar20["_ok"] = (bar20["high"] > bar20["low"]) & (bar20["volume"] > 0)

    dates12 = bar12.index
    dprev = dates12 - pd.Timedelta(days=1)

    has_prev20 = dprev.isin(bar20.index)
    has_prev12 = dprev.isin(bar12.index)
    valid_pair = has_prev20 & has_prev12

    d_sel = dates12[valid_pair]
    dprev_sel = dprev[valid_pair]

    if len(d_sel) == 0:
        return pd.DataFrame(columns=["r_noche", "r_contado_prev", "A", "ok", "entry_ts"]), work

    close_B = bar12.loc[d_sel, "close"].values
    ok_B = bar12.loc[d_sel, "_ok"].values
    orig_B = bar12.loc[d_sel, "_orig"].values

    close_A = bar20.loc[dprev_sel, "close"].values
    ok_A20 = bar20.loc[dprev_sel, "_ok"].values

    close_12prev = bar12.loc[dprev_sel, "close"].values
    ok_12prev = bar12.loc[dprev_sel, "_ok"].values

    integrity_ok = ok_B & ok_A20 & ok_12prev

    with np.errstate(divide="ignore", invalid="ignore"):
        r_noche = np.log(close_B / close_A)
        r_contado_prev = np.log(close_A / close_12prev)

    night = pd.DataFrame(
        {
            "r_noche": r_noche,
            "r_contado_prev": r_contado_prev,
            "A": close_A,
            "ok": integrity_ok,
            "entry_ts": orig_B,
        },
        index=d_sel,
    )
    night = night.sort_index()
    night = night[night["ok"]]
    return night, work


def _compute_med(night, n_escala):
    abs_r = night["r_noche"].abs()
    med = abs_r.rolling(window=int(n_escala), min_periods=int(n_escala)).median().shift(1)
    return med


def indicators(df, umbral_noche, n_escala, hold_max):
    out = pd.DataFrame(
        index=df.index,
        columns=["r_noche", "r_contado_prev", "med_escala", "umbral_nivel"],
        dtype=float,
    )
    night, _ = _build_night_table(df)
    if len(night) == 0:
        return out

    med = _compute_med(night, n_escala)
    umbral_nivel = -float(umbral_noche) * med

    out.loc[night["entry_ts"].values, "r_noche"] = night["r_noche"].values
    out.loc[night["entry_ts"].values, "r_contado_prev"] = night["r_contado_prev"].values
    out.loc[night["entry_ts"].values, "med_escala"] = med.values
    out.loc[night["entry_ts"].values, "umbral_nivel"] = umbral_nivel.values
    return out


def generate_signals(df, umbral_noche, n_escala, hold_max):
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    night, work = _build_night_table(df)
    if len(night) == 0:
        return entries, exits

    med = _compute_med(night, n_escala)
    night = night.assign(med=med.values)

    cond = (
        (night["r_contado_prev"] >= 0)
        & night["med"].notna()
        & (night["r_noche"] <= -float(umbral_noche) * night["med"])
    )

    sel = night[cond]
    if len(sel) == 0:
        return entries, exits

    entries.loc[sel["entry_ts"].values] = True

    hour = work["_hour"].values
    contado_mask = (hour == 16) | (hour == 20)
    contado_idx = df.index[contado_mask]
    contado_close = df.loc[contado_idx, "close"].values
    contado_arr = contado_idx.values

    hm = int(hold_max)

    for ts, A_val in zip(sel["entry_ts"].values, sel["A"].values):
        pos = np.searchsorted(contado_arr, ts, side="right")
        window_idx = contado_idx[pos: pos + hm]
        window_close = contado_close[pos: pos + hm]
        if len(window_idx) == 0:
            continue
        hit = np.where(window_close >= A_val)[0]
        if len(hit) > 0:
            exit_ts = window_idx[hit[0]]
        else:
            exit_ts = window_idx[-1]
        exits.loc[exit_ts] = True

    return entries, exits