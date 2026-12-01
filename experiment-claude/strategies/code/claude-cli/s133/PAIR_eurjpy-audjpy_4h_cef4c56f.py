import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (40, 260, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "vol_pct_min": (5.0, 50.0, "float"),
}

# Ventana fija (no ajustable) usada solo para ubicar el percentil de la
# desviación típica del spread dentro de su propio historial reciente.
_VOL_WINDOW = 500


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_pct_min):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(lookback, min_periods=lookback).mean()
    spread_std = spread.rolling(lookback, min_periods=lookback).std()
    z = (spread - spread_mean) / spread_std

    def _pct_rank(x):
        # rango percentil del valor actual (última posición de la ventana)
        # respecto a su propio historial trasero: no usa información futura.
        last = x[-1]
        return np.mean(x <= last)

    std_pct_rank = spread_std.rolling(
        _VOL_WINDOW, min_periods=lookback
    ).apply(_pct_rank, raw=True)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["std_pct_rank"] = std_pct_rank
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_pct_min):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_pct_min)
    z_vals = ind["z"].values
    vol_ok_vals = (ind["std_pct_rank"] >= (vol_pct_min / 100.0)).values

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]
        vol_ok = bool(vol_ok_vals[i]) if not pd.isna(vol_ok_vals[i]) else False
        z_valid = not math.isnan(zi)

        if position == 0:
            if z_valid and vol_ok and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif z_valid and vol_ok and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            time_stop = bars_in_trade >= hold_max
            mean_revert = z_valid and abs(zi) < z_exit

            if position == 1 and (mean_revert or time_stop):
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
            elif position == -1 and (mean_revert or time_stop):
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short