import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "vol_len": (5, 40, "int"),
    "vol_lo": (0.05, 0.4, "float"),
}


def _log_ratio_stats(df_a, df_b, lookback, vol_len):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    mean = log_ratio.rolling(lookback, min_periods=lookback).mean()
    std = log_ratio.rolling(lookback, min_periods=lookback).std()
    z = (log_ratio - mean) / std

    vol_short = log_ratio.rolling(vol_len, min_periods=vol_len).std()
    # percentil histórico (expandido, solo pasado) de la volatilidad corta
    vol_pct = vol_short.expanding(min_periods=vol_len).apply(
        lambda s: (s <= s.iloc[-1]).mean() if len(s) > 0 else np.nan,
        raw=False,
    )
    return log_ratio, mean, std, z, vol_short, vol_pct


def indicators(df_a, df_b, lookback, z_entry, z_exit, vol_len, vol_lo):
    log_ratio, mean, std, z, vol_short, vol_pct = _log_ratio_stats(
        df_a, df_b, lookback, vol_len
    )
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["vol_short"] = vol_short
    out["vol_pct"] = vol_pct
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, vol_len, vol_lo):
    log_ratio, mean, std, z, vol_short, vol_pct = _log_ratio_stats(
        df_a, df_b, lookback, vol_len
    )

    vol_ok = (vol_pct >= vol_lo) & (vol_pct <= (1.0 - vol_lo))
    valid = z.notna() & vol_pct.notna()

    cheap = valid & vol_ok & (z < -z_entry)   # spread barato -> largo spread
    expensive = valid & vol_ok & (z > z_entry)  # spread caro -> corto spread

    exit_cond = valid & (z.abs() < z_exit)

    long_entries = cheap & ~expensive
    short_entries = expensive & ~cheap

    # asegurar exclusividad total entre las cuatro señales
    long_entries = long_entries & ~short_entries
    short_entries = short_entries & ~long_entries

    long_exits = exit_cond & ~long_entries
    short_exits = exit_cond & ~short_entries

    long_entries = long_entries.fillna(False)
    short_entries = short_entries.fillna(False)
    long_exits = long_exits.fillna(False)
    short_exits = short_exits.fillna(False)

    return long_entries, long_exits, short_entries, short_exits