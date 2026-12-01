import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (8, 48, "int"),
    "m": (0.02, 0.18, "float"),
    "tp_mult": (1.0, 3.5, "float"),
    "hold_max": (6, 24, "int"),
}


def _share_up(close, volume, w):
    # retorno barra a barra para clasificar volumen alcista/bajista
    ret = close.diff()
    up_vol = volume.where(ret > 0, 0.0)
    sum_up = up_vol.rolling(window=w, min_periods=w).sum()
    sum_vol = volume.rolling(window=w, min_periods=w).sum()
    share = sum_up / sum_vol.replace(0, np.nan)
    return share


def indicators(df, w, m, tp_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    share_recent = _share_up(close, volume, w)
    share_prev = share_recent.shift(w)

    diff_share = share_recent - share_prev

    # ATR14 clasico, solo informacion pasada
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    close_shift_w = close.shift(w)
    dir_confirmed = close > close_shift_w

    cond_growth = diff_share >= m
    cond_dominant = share_recent > 0.5
    condition_now = cond_growth & cond_dominant & dir_confirmed

    out = pd.DataFrame(index=df.index)
    out["share_recent"] = share_recent
    out["share_prev"] = share_prev
    out["diff_share"] = diff_share
    out["atr14"] = atr14
    out["dir_confirmed"] = dir_confirmed.astype(float)
    out["condition_now"] = condition_now.astype(float)
    return out


def generate_signals(df, w, m, tp_mult, hold_max):
    close = df["close"]
    ind = indicators(df, w, m, tp_mult, hold_max)

    condition_now = ind["condition_now"].astype(bool)
    condition_prev = condition_now.shift(1).fillna(False).astype(bool)

    # primera senal del episodio: condicion verdadera ahora y falsa en la barra previa
    first_cross = condition_now & (~condition_prev)

    # excluir barras de hora 00:00 como barras operables para entrada
    is_tradeable = df.index.hour != 0
    is_tradeable = pd.Series(is_tradeable, index=df.index)

    atr14 = ind["atr14"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_pos = 0
    pending_exit = False

    close_vals = close.values
    atr_vals = atr14.values
    first_cross_vals = first_cross.values
    tradeable_vals = is_tradeable.values

    for i in range(n):
        if not in_position:
            if (
                tradeable_vals[i]
                and first_cross_vals[i]
                and not math.isnan(atr_vals[i])
                and close_vals[i] > 0
            ):
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_in_pos = 0
                pending_exit = False
        else:
            # las salidas no se ejecutan en barra no operable, se difieren
            if not tradeable_vals[i]:
                continue

            bars_in_pos += 1

            tp_level = entry_price * (1 + tp_mult * entry_atr / entry_price)
            sl_level = entry_price * (1 - 0.5 * tp_mult * entry_atr / entry_price)

            hit_tp = close_vals[i] >= tp_level
            hit_sl = close_vals[i] <= sl_level
            hit_time = bars_in_pos >= hold_max

            if hit_tp or hit_sl or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_pos = 0

    return entries, exits