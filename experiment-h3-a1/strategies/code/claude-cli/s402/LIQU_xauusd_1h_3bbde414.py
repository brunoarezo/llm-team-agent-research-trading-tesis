import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_pct": (5, 45, "float"),
    "lookback": (60, 600, "int"),
    "move_atr": (0.3, 2.0, "float"),
    "atr_window": (10, 60, "int"),
    "max_hold": (2, 15, "int"),
}


def indicators(df, vol_pct, lookback, move_atr, atr_window, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # True range y ATR (basados en barras ya cerradas, sin shift negativo)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    # Retorno de cierre a cierre de la barra ya cerrada
    ret = close.pct_change(1)
    ret_atr = ret * close.shift(1) / atr  # desplazamiento en unidades de ATR

    # Percentil rolling del volumen actual dentro de la ventana lookback
    # (usando solo datos pasados, incluida la propia barra actual ya cerrada)
    vol_rank_pct = (
        volume.rolling(lookback, min_periods=lookback)
        .rank(pct=True)
        * 100.0
    )

    vol_median = volume.rolling(lookback, min_periods=lookback).median()

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret_atr": ret_atr,
            "vol_rank_pct": vol_rank_pct,
            "vol_median": vol_median,
            "volume": volume,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_pct, lookback, move_atr, atr_window, max_hold):
    ind = indicators(df, vol_pct, lookback, move_atr, atr_window, max_hold)

    low_liquidity = ind["vol_rank_pct"] <= vol_pct
    down_move = ind["ret_atr"] < -move_atr

    raw_entry = (low_liquidity & down_move).fillna(False)

    # Las señales se usan para operar en la barra siguiente a su cierre,
    # por lo que basta con que estén alineadas con la barra ya cerrada actual.
    entries = raw_entry.copy()

    n = len(df)
    exits = pd.Series(False, index=df.index)
    volume = df["volume"].values
    vol_median = ind["vol_median"].values

    in_position = False
    entry_idx = -1

    entries_arr = entries.values
    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
        else:
            held = i - entry_idx
            liquidity_back = (
                not np.isnan(vol_median[i]) and volume[i] > vol_median[i]
            )
            if liquidity_back or held >= max_hold:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    entries = entries & ~entries.shift(1).fillna(False).astype(bool) | entries
    # Evitar reentradas mientras ya se está en posición: anulamos entradas
    # que caerían dentro de un periodo ya abierto.
    in_pos_mask = pd.Series(False, index=df.index)
    in_position = False
    entry_idx = -1
    final_entries = pd.Series(False, index=df.index)
    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                in_position = True
                entry_idx = i
                final_entries.iloc[i] = True
        else:
            held = i - entry_idx
            liquidity_back = (
                not np.isnan(vol_median[i]) and volume[i] > vol_median[i]
            )
            if liquidity_back or held >= max_hold:
                in_position = False
                entry_idx = -1

    return final_entries, exits