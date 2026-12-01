import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "q_bajo": (0.05, 0.45, "float"),
    "n_rango": (5, 60, "int"),
    "hold_bars": (2, 16, "int"),
    "min_range_mult": (0.5, 2.0, "float"),
}


def _session_stats(df, n_rango):
    idx = df.index
    hours = idx.hour
    ny_mask = np.isin(hours, [13, 15, 17, 19])
    day = idx.floor("D")

    ny_df = pd.DataFrame(
        {"high": df["high"].values, "low": df["low"].values,
         "close": df["close"].values, "day": day, "hour": hours},
        index=idx,
    )[ny_mask]

    if ny_df.empty:
        sess_out = pd.DataFrame(columns=["pos", "rango", "rango_mediana", "mid"])
        sess_out.index = pd.DatetimeIndex([], name=idx.name)
        return sess_out

    sess_high = ny_df.groupby("day")["high"].max()
    sess_low = ny_df.groupby("day")["low"].min()
    close19 = ny_df[ny_df["hour"] == 19].groupby("day")["close"].last()

    sess = pd.DataFrame({"sess_high": sess_high, "sess_low": sess_low})
    sess["sess_close"] = close19
    sess = sess.sort_index()

    rango = sess["sess_high"] - sess["sess_low"]
    rango_safe = rango.replace(0, np.nan)
    pos = (sess["sess_close"] - sess["sess_low"]) / rango_safe
    mid = (sess["sess_high"] + sess["sess_low"]) / 2.0
    # mediana de las n_rango sesiones cerradas PREVIAS a la sesion actual (se excluye la propia)
    rango_mediana = rango.rolling(n_rango, min_periods=n_rango).median().shift(1)

    sess_out = pd.DataFrame(
        {"pos": pos, "rango": rango, "rango_mediana": rango_mediana, "mid": mid}
    )
    # la informacion de la sesion NY (13:00-21:00 UTC) solo esta disponible desde las 21:00 en adelante
    sess_out.index = sess_out.index + pd.Timedelta(hours=21)
    sess_out = sess_out.sort_index()
    return sess_out


def _causal_session_merge(df, n_rango):
    sess_avail = _session_stats(df, n_rango)
    df_sorted = df.sort_index()

    if sess_avail.empty:
        out = pd.DataFrame(
            {"pos": np.nan, "rango": np.nan, "rango_mediana": np.nan, "mid": np.nan},
            index=df.index,
        )
        return out

    left = df_sorted.reset_index()
    ts_col = left.columns[0]
    right = sess_avail.reset_index().rename(columns={sess_avail.index.name or "index": "avail_time"})
    if "avail_time" not in right.columns:
        right = right.rename(columns={right.columns[0]: "avail_time"})

    merged = pd.merge_asof(
        left, right, left_on=ts_col, right_on="avail_time", direction="backward"
    )
    merged.index = df_sorted.index
    out = merged[["pos", "rango", "rango_mediana", "mid"]].reindex(df.index)
    return out


def indicators(df, q_bajo, n_rango, hold_bars, min_range_mult):
    stats = _causal_session_merge(df, n_rango)
    out = pd.DataFrame(index=df.index)
    out["pos"] = stats["pos"]
    out["rango"] = stats["rango"]
    out["rango_mediana"] = stats["rango_mediana"]
    out["mid"] = stats["mid"]
    out["umbral_rango"] = min_range_mult * stats["rango_mediana"]
    return out


def generate_signals(df, q_bajo, n_rango, hold_bars, min_range_mult):
    ind = indicators(df, q_bajo, n_rango, hold_bars, min_range_mult)

    entry_bar_mask = pd.Series(df.index.hour == 21, index=df.index)
    cond_pos = ind["pos"] < q_bajo
    cond_rango = ind["rango"] > (min_range_mult * ind["rango_mediana"])

    entries = (entry_bar_mask & cond_pos & cond_rango).fillna(False).astype(bool)

    mid_ref = pd.Series(np.where(entries, ind["mid"], np.nan), index=df.index).ffill()

    n = len(df)
    entry_positions = pd.Series(np.arange(n), index=df.index, dtype=float).where(entries)
    entry_positions_ffill = entry_positions.ffill()
    bars_since_entry = pd.Series(np.arange(n) - entry_positions_ffill.values, index=df.index)

    exit_time = bars_since_entry >= hold_bars
    exit_price = df["close"] > mid_ref

    exits = (exit_time.fillna(False) | exit_price.fillna(False)).astype(bool)

    return entries, exits