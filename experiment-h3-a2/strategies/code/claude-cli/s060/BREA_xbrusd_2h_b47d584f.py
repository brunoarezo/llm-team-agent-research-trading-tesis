import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (4, 16, "int"),
    "comp_k": (0.3, 0.9, "float"),
    "tick_mult": (1.0, 2.0, "float"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, comp_n, comp_k, tick_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    comp_n_i = int(comp_n)
    lookback_n = comp_n_i * 4

    comp_high = high.rolling(comp_n_i).max()
    comp_low = low.rolling(comp_n_i).min()
    comp_range = comp_high - comp_low

    # rango de las comp_n*4 barras previas a la ventana de compresión
    prior_high = high.shift(comp_n_i).rolling(lookback_n).max()
    prior_low = low.shift(comp_n_i).rolling(lookback_n).min()
    prior_range = prior_high - prior_low

    is_compressed = comp_range < (comp_k * prior_range)

    comp_vol_max = volume.rolling(comp_n_i).max()
    breakout_level = comp_high

    range_mid = (comp_high + comp_low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["comp_range"] = comp_range
    out["prior_range"] = prior_range
    out["is_compressed"] = is_compressed.astype(float)
    out["breakout_level"] = breakout_level
    out["comp_vol_max"] = comp_vol_max
    out["volume"] = volume
    out["range_mid"] = range_mid
    return out


def generate_signals(df, comp_n, comp_k, tick_mult, max_hold):
    ind = indicators(df, comp_n, comp_k, tick_mult, max_hold)
    close = df["close"]

    # Usamos valores de la barra anterior para is_compressed, breakout_level
    # y comp_vol_max porque esos rolling incluyen la barra actual en su
    # propia ventana de comp_n; al desplazar un paso garantizamos que la
    # condición de compresión y el nivel de ruptura se basan en barras ya
    # cerradas ANTES de la barra que evaluamos como ruptura.
    is_compressed_prev = ind["is_compressed"].shift(1).fillna(0).astype(bool)
    breakout_level_prev = ind["breakout_level"].shift(1)
    comp_vol_max_prev = ind["comp_vol_max"].shift(1)

    breakout_up = close > breakout_level_prev
    tick_expansion = df["volume"] > (tick_mult * comp_vol_max_prev)

    entries = is_compressed_prev & breakout_up & tick_expansion
    entries = entries.fillna(False)

    range_mid_prev = ind["range_mid"].shift(1)
    exit_mid = close < range_mid_prev
    exit_mid = exit_mid.fillna(False)

    # Salida temporal: max_hold barras tras cada entrada individual.
    max_hold_i = int(max_hold)
    entry_idx = np.where(entries.to_numpy(), np.arange(len(entries)), -1)
    last_entry_idx = pd.Series(entry_idx, index=df.index).replace(-1, np.nan).ffill()
    bars_since_entry = np.arange(len(df)) - last_entry_idx.to_numpy()
    exit_time = pd.Series(bars_since_entry >= max_hold_i, index=df.index)
    exit_time = exit_time & last_entry_idx.notna()

    exits = (exit_mid | exit_time).fillna(False)

    return entries.astype(bool), exits.astype(bool)