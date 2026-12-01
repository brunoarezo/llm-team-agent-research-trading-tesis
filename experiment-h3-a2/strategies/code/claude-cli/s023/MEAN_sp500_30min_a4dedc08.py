import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 60, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "atr_period": (10, 40, "int"),
    "range_mult": (0.5, 1.5, "float"),
    "max_hold": (5, 60, "int"),
}


def _compute_core(df, vol_lookback, vol_mult, atr_period, range_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    bar_range = high - low

    # True range / ATR usando solo información pasada (evita auto-referencia
    # de la propia barra en su umbral de volatilidad).
    tr = pd.concat(
        [
            bar_range,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.shift(1).rolling(atr_period, min_periods=atr_period).mean()

    # Media de volumen calculada sobre barras anteriores, no incluye la barra actual.
    vol_ma = volume.shift(1).rolling(vol_lookback, min_periods=vol_lookback).mean()

    vol_ratio = volume / vol_ma
    range_ratio = bar_range / atr

    # Posición del cierre dentro del rango de su propia barra: 0 = low, 1 = high.
    safe_range = bar_range.replace(0.0, np.nan)
    close_pos = (close - low) / safe_range

    # Barra de absorción: pico de volumen + rango contenido + cierre en el
    # tercio inferior de su propio rango (desequilibrio vendedor absorbido).
    lower_third = close_pos <= (1.0 / 3.0)
    volume_spike = vol_ratio > vol_mult
    contained_range = range_ratio < range_mult

    absorption = (volume_spike & contained_range & lower_third).fillna(False)

    # Entrada al cierre de la barra siguiente a la barra de absorción.
    entries = absorption.shift(1).fillna(False)

    trade_id = entries.cumsum()

    ref_high_raw = pd.Series(np.where(entries, high.shift(1), np.nan), index=df.index)
    ref_high = ref_high_raw.groupby(trade_id).ffill()

    ref_low_raw = pd.Series(np.where(entries, low.shift(1), np.nan), index=df.index)
    ref_low = ref_low_raw.groupby(trade_id).ffill()

    bars_since_entry = df.groupby(trade_id).cumcount().astype(float)
    bars_since_entry = bars_since_entry.where(trade_id > 0, np.nan)

    exit_target = close > ref_high
    exit_stop = close < ref_low
    exit_time = bars_since_entry >= max_hold

    exits = ((exit_target | exit_stop | exit_time) & (trade_id > 0)).fillna(False)

    return {
        "vol_ma": vol_ma,
        "atr": atr,
        "vol_ratio": vol_ratio,
        "range_ratio": range_ratio,
        "close_pos": close_pos,
        "absorption": absorption.astype(int),
        "ref_high": ref_high,
        "ref_low": ref_low,
        "bars_since_entry": bars_since_entry,
        "entries": entries,
        "exits": exits,
    }


def indicators(df, vol_lookback, vol_mult, atr_period, range_mult, max_hold):
    core = _compute_core(df, vol_lookback, vol_mult, atr_period, range_mult, max_hold)
    return pd.DataFrame(
        {
            "vol_ma": core["vol_ma"],
            "atr": core["atr"],
            "vol_ratio": core["vol_ratio"],
            "range_ratio": core["range_ratio"],
            "close_pos": core["close_pos"],
            "absorption": core["absorption"],
            "ref_high": core["ref_high"],
            "ref_low": core["ref_low"],
            "bars_since_entry": core["bars_since_entry"],
        },
        index=df.index,
    )


def generate_signals(df, vol_lookback, vol_mult, atr_period, range_mult, max_hold):
    core = _compute_core(df, vol_lookback, vol_mult, atr_period, range_mult, max_hold)
    entries = core["entries"].reindex(df.index).fillna(False).astype(bool)
    exits = core["exits"].reindex(df.index).fillna(False).astype(bool)
    return entries, exits