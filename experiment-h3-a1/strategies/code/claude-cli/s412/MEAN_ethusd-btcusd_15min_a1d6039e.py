import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "win": (20, 250, "int"),
    "k_sigma": (1.0, 4.5, "float"),
    "vol_mult": (0.8, 2.5, "float"),
    "rec_frac": (0.2, 0.9, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df_a, df_b, win, k_sigma, vol_mult, rec_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    ds = spread - spread.shift(1)
    sigma_ds = ds.rolling(win).std()

    ret_b = close_b.pct_change()

    vol_a = df_a["volume"]
    median_vol_a = vol_a.rolling(win).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["ds"] = ds
    out["sigma_ds"] = sigma_ds
    out["ret_b"] = ret_b
    out["vol_a"] = vol_a
    out["median_vol_a"] = median_vol_a
    out["z_ds"] = ds / sigma_ds
    return out


def generate_signals(df_a, df_b, win, k_sigma, vol_mult, rec_frac, hold_max):
    ind = indicators(df_a, df_b, win, k_sigma, vol_mult, rec_frac, hold_max)

    spread = ind["spread"]
    ds = ind["ds"]
    sigma_ds = ind["sigma_ds"]
    ret_b = ind["ret_b"]
    vol_a = ind["vol_a"]
    median_vol_a = ind["median_vol_a"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    # Condición de señal barata (dislocación vertical hacia abajo del spread):
    # comprar A (ethusd), vender B (btcusd) -> largo el spread
    cond_disloc = ds < (-k_sigma * sigma_ds)
    cond_market_down = ret_b < 0
    cond_volume = vol_a > (vol_mult * median_vol_a)

    raw_signal = cond_disloc & cond_market_down & cond_volume
    raw_signal = raw_signal.fillna(False)

    valid = sigma_ds.notna() & median_vol_a.notna() & ret_b.notna() & ds.notna()
    raw_signal = raw_signal & valid

    in_position = False
    entry_idx = -1
    spread_before = np.nan
    ds_at_signal = np.nan

    spread_vals = spread.values
    ds_vals = ds.values
    sigma_vals = sigma_ds.values
    signal_vals = raw_signal.values

    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if signal_vals[i]:
                # entrada en la barra siguiente
                if i + 1 < n:
                    long_entries[i + 1] = True
                    in_position = True
                    entry_idx = i + 1
                    spread_before = spread_vals[i - 1] if i - 1 >= 0 else np.nan
                    ds_at_signal = ds_vals[i]
        else:
            bars_held = i - entry_idx
            if bars_held < 0:
                continue

            exit_now = False

            # (a) recuperación de la dislocación
            if not np.isnan(spread_before) and not np.isnan(ds_at_signal):
                target = spread_before - (1 - rec_frac) * abs(ds_at_signal)
                if spread_vals[i] >= target:
                    exit_now = True

            # (b) tiempo máximo
            if bars_held >= hold_max:
                exit_now = True

            # (c) corte de cola: el spread sigue cayendo stop_sigma adicionales
            entry_level = spread_vals[entry_idx] if entry_idx < n else np.nan
            sigma_at_entry = sigma_vals[entry_idx] if entry_idx < n and not np.isnan(sigma_vals[entry_idx]) else np.nan
            stop_sigma = 3.0  # fijo: corte de cola de cola larga, no es un parámetro libre de forma
            if not np.isnan(entry_level) and not np.isnan(sigma_at_entry):
                if spread_vals[i] < entry_level - stop_sigma * sigma_at_entry:
                    exit_now = True

            if exit_now:
                long_exits[i] = True
                in_position = False
                entry_idx = -1
                spread_before = np.nan
                ds_at_signal = np.nan

    entries_long = pd.Series(long_entries, index=df_a.index)
    exits_long = pd.Series(long_exits, index=df_a.index)

    # No se emite el lado corto (dislocación cara): la asimetría de profundidad
    # solo justifica económicamente el lado barato.
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    # Garantizar exclusividad
    overlap = entries_long & entries_short
    entries_long = entries_long & ~overlap
    entries_short = entries_short & ~overlap

    return entries_long, exits_long, entries_short, exits_short