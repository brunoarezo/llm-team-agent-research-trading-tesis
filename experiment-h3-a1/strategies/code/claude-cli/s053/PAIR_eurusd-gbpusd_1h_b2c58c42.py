import numpy as np
import pandas as pd

PARAM_SPACE = {
    "zscore_lookback": (20, 90, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "vol_lookback": (10, 60, "int"),
    "max_hold_bars": (10, 100, "int"),
}


def indicators(df_a, df_b, zscore_lookback, entry_z, exit_z, vol_lookback, max_hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Log-precio normalizado: cada precio dividido por su propia media
    # móvil (rebase), luego log. Aísla el movimiento relativo de cada pata
    # respecto a su propia tendencia reciente antes de compararlas.
    ma_a = close_a.rolling(zscore_lookback, min_periods=zscore_lookback).mean()
    ma_b = close_b.rolling(zscore_lookback, min_periods=zscore_lookback).mean()

    norm_log_a = np.log(close_a / ma_a)
    norm_log_b = np.log(close_b / ma_b)

    spread = norm_log_a - norm_log_b

    spread_mean = spread.rolling(zscore_lookback, min_periods=zscore_lookback).mean()
    spread_std = spread.rolling(zscore_lookback, min_periods=zscore_lookback).std()
    spread_std_safe = spread_std.replace(0.0, np.nan)

    zscore = (spread - spread_mean) / spread_std_safe

    # Volatilidad realizada del spread (variación bar a bar) y su umbral
    # de percentil 80 causal (expanding: solo usa historia hasta la barra
    # actual, nunca datos futuros).
    realized_vol = spread.diff().rolling(vol_lookback, min_periods=vol_lookback).std()
    vol_threshold = realized_vol.expanding(min_periods=vol_lookback).quantile(0.8)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "realized_vol": realized_vol,
            "vol_threshold": vol_threshold,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, zscore_lookback, entry_z, exit_z, vol_lookback, max_hold_bars):
    ind = indicators(df_a, df_b, zscore_lookback, entry_z, exit_z, vol_lookback, max_hold_bars)

    zscore = ind["zscore"].to_numpy()
    realized_vol = ind["realized_vol"].to_numpy()
    vol_threshold = ind["vol_threshold"].to_numpy()

    n = len(df_a)
    idx = df_a.index

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        z = zscore[i]
        rv = realized_vol[i]
        vt = vol_threshold[i]

        if np.isnan(z):
            continue

        vol_ok = (not np.isnan(rv)) and (not np.isnan(vt)) and (rv <= vt)

        if position == 0:
            if vol_ok and z < -entry_z:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif vol_ok and z > entry_z:
                entries_short[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if abs(z) <= exit_z or bars_held >= max_hold_bars:
                exits_long[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if abs(z) <= exit_z or bars_held >= max_hold_bars:
                exits_short[i] = True
                position = 0
                bars_held = 0

    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )