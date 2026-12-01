import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "periodo_sma": (20, 100, "int"),   # media móvil larga de tendencia (en barras de 2h)
    "hora_entrada": (4, 12, "int"),    # hora UTC objetivo de apertura institucional europea del lunes
    "h_barras": (2, 20, "int"),        # nº de barras de 2h que se mantiene la posición
    "k_atr": (0.5, 4.0, "float"),      # múltiplo de ATR para el stop de salida anticipada
    "atr_periodo": (5, 30, "int"),     # periodo del ATR
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, periodo_sma, hora_entrada, h_barras, k_atr, atr_periodo):
    sma = df["close"].rolling(window=periodo_sma, min_periods=periodo_sma).mean()
    tr = _true_range(df)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)  # 0 = lunes

    trend_ok = (df["close"] > sma).astype(float)
    is_monday = (dow == 0).astype(float)
    hour_ok = (hour >= hora_entrada).astype(float)

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "trend_ok": trend_ok,
            "is_monday": is_monday,
            "hour_ok": hour_ok,
            "hour": hour,
            "dow": dow,
        },
        index=df.index,
    )
    return out


def generate_signals(df, periodo_sma, hora_entrada, h_barras, k_atr, atr_periodo):
    ind = indicators(df, periodo_sma, hora_entrada, h_barras, k_atr, atr_periodo)

    close = df["close"].values
    sma = ind["sma"].values
    atr = ind["atr"].values
    is_monday = ind["is_monday"].values.astype(bool)
    hour_ok = ind["hour_ok"].values.astype(bool)
    trend_ok_arr = (df["close"] > ind["sma"]).values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    dates = df.index.normalize()

    in_position = False
    entry_price = np.nan
    atr_at_entry = np.nan
    bars_held = 0
    last_entry_date = None

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_level = entry_price - k_atr * atr_at_entry if not math.isnan(atr_at_entry) else -np.inf
            stop_hit = (not math.isnan(stop_level)) and close[i] <= stop_level
            time_hit = bars_held >= h_barras
            if stop_hit or time_hit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                atr_at_entry = np.nan
                bars_held = 0
        else:
            valid_filters = (
                not math.isnan(sma[i])
                and not math.isnan(atr[i])
                and is_monday[i]
                and hour_ok[i]
                and trend_ok_arr[i]
            )
            not_same_monday = (last_entry_date is None) or (dates[i] != last_entry_date)
            if valid_filters and not_same_monday:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                atr_at_entry = atr[i]
                bars_held = 0
                last_entry_date = dates[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s