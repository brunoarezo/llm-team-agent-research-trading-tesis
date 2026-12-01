import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "lookback_bars": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "vol_window": (50, 500, "int"),
    "vol_percentile_threshold": (0.70, 0.95, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, lookback_bars, entry_z, vol_window, vol_percentile_threshold, hold_max):
    # df_a = audjpy, df_b = eurjpy
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(lookback_bars).mean()
    spread_std = spread.rolling(lookback_bars).std()
    zscore = (spread - spread_mean) / spread_std

    # Volatilidad realizada del spread (sobre sus variaciones), causal
    spread_ret = spread.diff()
    realized_vol = spread_ret.rolling(lookback_bars).std()

    # Percentil causal de la vol actual dentro de su propia historia (vol_window barras),
    # calculado únicamente con datos hasta la barra actual (incluida).
    def _percentile_rank(x):
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        return float((valid <= last).mean())

    vol_percentile = realized_vol.rolling(vol_window, min_periods=vol_window).apply(
        _percentile_rank, raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    return out


def generate_signals(df_a, df_b, lookback_bars, entry_z, vol_window, vol_percentile_threshold, hold_max):
    ind = indicators(
        df_a, df_b, lookback_bars, entry_z, vol_window, vol_percentile_threshold, hold_max
    )
    z = ind["zscore"]
    vol_pct = ind["vol_percentile"]
    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z.iloc[i]
        vp = vol_pct.iloc[i]

        if pd.isna(zi):
            continue

        if position == 0:
            if pd.isna(vp):
                continue
            filtro_vol_ok = vp < vol_percentile_threshold
            if filtro_vol_ok and zi <= -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif filtro_vol_ok and zi >= entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if zi >= 0.0 or bars_in_pos >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if zi <= 0.0 or bars_in_pos >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short