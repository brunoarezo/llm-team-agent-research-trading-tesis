import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "rango_mult": (0.5, 1.3, "float"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hora_entrada, rango_mult, hold_bars, stop_atr):
    tr = _true_range(df)
    atr100 = tr.rolling(100, min_periods=100).mean()

    tr_sum6 = tr.rolling(6, min_periods=6).sum()
    tr_avg_ratio = tr_sum6 / (6.0 * atr100)

    ret6 = df["close"] / df["close"].shift(6) - 1.0

    hora = df.index.hour
    dow = df.index.dayofweek  # 0=lunes ... 6=domingo

    out = pd.DataFrame(index=df.index)
    out["atr100"] = atr100
    out["tr_sum6_over_avg"] = tr_avg_ratio
    out["ret6_prev"] = ret6
    out["hora"] = hora
    out["dow"] = dow
    out["is_hora_entrada"] = (hora == hora_entrada).astype(int)
    out["is_dow_valido"] = ((dow >= 0) & (dow <= 3)).astype(int)
    out["rango_contenido"] = (tr_avg_ratio < rango_mult).astype(int)
    out["ret6_no_positivo"] = (ret6 <= 0).astype(int)
    return out


def generate_signals(df, hora_entrada, rango_mult, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, rango_mult, hold_bars, stop_atr)

    cond_hora = df.index.hour == hora_entrada
    cond_dow = (df.index.dayofweek >= 0) & (df.index.dayofweek <= 3)
    cond_rango = ind["tr_sum6_over_avg"] < rango_mult
    cond_ret = ind["ret6_prev"] <= 0

    valid = ind["tr_sum6_over_avg"].notna() & ind["ret6_prev"].notna()

    entries_raw = cond_hora & cond_dow & cond_rango & cond_ret & valid
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr100 = ind["atr100"].values
    entry_idx_arr = np.flatnonzero(entries_raw.values)

    in_position = False
    pos_entry_i = -1
    pos_entry_price = np.nan
    pos_atr = np.nan

    entries_bool = entries_raw.values.copy()

    for i in range(n):
        if in_position:
            bars_since = i - pos_entry_i
            stop_hit = False
            if not math.isnan(pos_atr) and pos_atr > 0:
                ret_since_entry = close[i] / pos_entry_price - 1.0
                if ret_since_entry < -stop_atr * (pos_atr / pos_entry_price):
                    stop_hit = True
            time_hit = bars_since >= hold_bars
            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                pos_entry_i = -1
                pos_entry_price = np.nan
                pos_atr = np.nan
                # allow re-entry same bar only if signal true and not already in position
                if entries_bool[i]:
                    entries.iloc[i] = True
                    in_position = True
                    pos_entry_i = i
                    pos_entry_price = close[i]
                    pos_atr = atr100[i]
            else:
                entries_bool[i] = False
        else:
            if entries_bool[i]:
                entries.iloc[i] = True
                in_position = True
                pos_entry_i = i
                pos_entry_price = close[i]
                pos_atr = atr100[i]

    if in_position:
        exits.iloc[n - 1] = True

    return entries, exits