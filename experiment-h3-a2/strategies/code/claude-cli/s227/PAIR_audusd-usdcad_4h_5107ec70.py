import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (8, 60, "int"),
    "z_win": (30, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "vol_pct": (0.3, 0.9, "float"),
    "hold_max": (4, 18, "int"),
}


def _spread_and_zscore(df_a, df_b, lookback, z_win):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    # Alinear el signo: audusd (A) largo natural del bloque de materias primas,
    # -usdcad (B) también largo del bloque (CAD fuerte -> usdcad baja).
    aligned_diff = ret_a - (-ret_b)

    spread = aligned_diff.rolling(lookback, min_periods=lookback).sum()

    mean = spread.rolling(z_win, min_periods=z_win).mean()
    std = spread.rolling(z_win, min_periods=z_win).std()
    zscore = (spread - mean) / std.replace(0, np.nan)

    # Volatilidad realizada de cada pata sobre la ventana lookback
    vol_a = ret_a.rolling(lookback, min_periods=lookback).std()
    vol_b = ret_b.rolling(lookback, min_periods=lookback).std()

    return ret_a, ret_b, spread, mean, std, zscore, vol_a, vol_b


def indicators(df_a, df_b, lookback, z_win, z_entry, vol_pct, hold_max):
    ret_a, ret_b, spread, mean, std, zscore, vol_a, vol_b = _spread_and_zscore(
        df_a, df_b, lookback, z_win
    )

    # Percentil expandido (solo pasado) de la volatilidad combinada de ambas patas
    combined_vol = vol_a.combine(vol_b, max)
    min_periods = max(z_win, lookback)
    vol_rank = combined_vol.expanding(min_periods=min_periods).apply(
        lambda x: (x < x[-1]).mean() if len(x) > 0 and not np.isnan(x[-1]) else np.nan,
        raw=True,
    )

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b_neg"] = -ret_b
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["combined_vol"] = combined_vol
    out["vol_rank"] = vol_rank
    out["low_vol_ok"] = vol_rank <= vol_pct
    return out


def generate_signals(df_a, df_b, lookback, z_win, z_entry, vol_pct, hold_max):
    ind = indicators(df_a, df_b, lookback, z_win, z_entry, vol_pct, hold_max)
    zscore = ind["zscore"]
    low_vol_ok = ind["low_vol_ok"].fillna(False)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = zscore.values
    vol_ok_vals = low_vol_ok.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        z = z_vals[i]
        vol_ok = vol_ok_vals[i]

        if np.isnan(z):
            continue

        if position == 0:
            if z <= -z_entry and vol_ok:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif z >= z_entry and vol_ok:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if z >= 0 or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if z <= 0 or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short