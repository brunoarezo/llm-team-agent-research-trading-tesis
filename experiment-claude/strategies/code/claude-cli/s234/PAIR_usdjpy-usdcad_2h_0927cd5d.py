import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_band": (0.3, 1.5, "float"),
    "hold_max": (10, 80, "int"),
}


def _spread_z(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ma_a = log_a.rolling(lookback).mean()
    ma_b = log_b.rolling(lookback).mean()

    resc_a = log_a - ma_a
    resc_b = log_b - ma_b

    spread = resc_a - resc_b

    spread_mean = spread.rolling(lookback).mean()
    spread_std = spread.rolling(lookback).std()

    z = (spread - spread_mean) / spread_std.replace(0, np.nan)

    vol_median = spread_std.rolling(lookback * 3).median()

    return spread, spread_mean, spread_std, z, vol_median


def indicators(df_a, df_b, lookback, z_in, z_band, hold_max):
    spread, spread_mean, spread_std, z, vol_median = _spread_z(df_a, df_b, lookback)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["vol_median"] = vol_median
    out["vol_ok"] = spread_std > vol_median
    return out


def generate_signals(df_a, df_b, lookback, z_in, z_band, hold_max):
    spread, spread_mean, spread_std, z, vol_median = _spread_z(df_a, df_b, lookback)

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    vol_ok = (spread_std > vol_median).to_numpy()
    z_arr = z.to_numpy()

    exit_level_long = -z_in + z_band   # z sube hasta aqui -> spread barato deja de estarlo (cierra largo)
    exit_level_short = z_in - z_band   # z baja hasta aqui -> spread caro deja de estarlo (cierra corto)
    blowup_long = -3.0 * z_in
    blowup_short = 3.0 * z_in

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_arr[i]
        ok = vol_ok[i]

        if np.isnan(zi):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 1:
            bars_in_pos += 1
            if zi <= blowup_long or zi >= exit_level_long or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi >= blowup_short or zi <= exit_level_short or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if zi <= -z_in and ok:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_in and ok:
                es[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short