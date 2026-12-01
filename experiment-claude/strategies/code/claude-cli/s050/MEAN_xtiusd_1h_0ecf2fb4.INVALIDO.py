import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_pct": (0.001, 0.02, "float"),
    "vol_window": (10, 40, "int"),
    "hold_max": (3, 20, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_period": (5, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, gap_pct, vol_window, hold_max, stop_atr, atr_period):
    vol_window = int(vol_window)
    atr_period = int(atr_period)

    prev_close = df["close"].shift(1)
    # umbral de hueco bajista: open actual por debajo del close previo * (1 - gap_pct)
    gap_threshold = prev_close * (1 - gap_pct)
    gap_down = df["open"] < gap_threshold
    gap_size = (prev_close - df["open"]) / prev_close

    # media de volumen de las N barras previas (sin incluir la barra actual)
    vol_avg = df["volume"].shift(1).rolling(vol_window, min_periods=vol_window).mean()
    vol_ratio = df["volume"] / vol_avg

    # ATR
    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # barra de confirmacion: la barra siguiente a un hueco bajista
    is_confirmation_bar = gap_down.shift(1).fillna(False)
    bullish_bar = df["close"] > df["open"]

    out = pd.DataFrame(index=df.index)
    out["prev_close"] = prev_close
    out["gap_down"] = gap_down.astype(float)
    out["gap_size"] = gap_size
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["is_confirmation_bar"] = is_confirmation_bar.astype(float)
    out["bullish_bar"] = bullish_bar.astype(float)
    # nivel objetivo de cierre del hueco: el close previo al hueco, propagado
    gap_close_target = prev_close.where(gap_down)
    out["gap_close_target"] = gap_close_target.ffill()
    # minimo de la barra del hueco (para el stop), propagado mientras la operacion este activa
    gap_bar_low = df["low"].where(gap_down)
    out["gap_bar_low"] = gap_bar_low.ffill()

    return out


def generate_signals(df, gap_pct, vol_window, hold_max, stop_atr, atr_period):
    ind = indicators(df, gap_pct, vol_window, hold_max, stop_atr, atr_period)
    hold_max = int(hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_confirmation_bar = ind["is_confirmation_bar"].astype(bool)
    bullish_bar = ind["bullish_bar"].astype(bool)
    vol_ratio = ind["vol_ratio"]

    # condicion de entrada: barra de confirmacion, alcista, con volumen por encima de la media
    entry_cond = is_confirmation_bar & bullish_bar & (vol_ratio > 1.0)
    entry_cond = entry_cond.fillna(False)
    entries = entry_cond.copy()

    close = df["close"].values
    low = df["low"].values
    gap_close_target = ind["gap_close_target"].values
    gap_bar_low = ind["gap_bar_low"].values
    atr = ind["atr"].values
    stop_atr_val = float(stop_atr)

    entries_arr = entries.values
    exits_arr = exits.values

    in_position = False
    bars_in_trade = 0
    target = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            price = close[i]

            hit_target = (not np.isnan(target)) and price >= target
            hit_stop = (not np.isnan(stop_level)) and price < stop_level
            hit_time = bars_in_trade >= hold_max

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                target = np.nan
                stop_level = np.nan
            continue

        if entries_arr[i]:
            # el nivel objetivo y el stop se fijan usando datos hasta la barra actual
            target = gap_close_target[i]
            gbl = gap_bar_low[i]
            atr_i = atr[i]
            if not np.isnan(gbl) and not np.isnan(atr_i):
                stop_level = gbl - stop_atr_val * atr_i
            else:
                stop_level = np.nan
            in_position = True
            bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits