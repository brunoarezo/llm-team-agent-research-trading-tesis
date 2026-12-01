import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "vol_pct": (30.0, 80.0, "float"),
    "max_hold": (5, 80, "int"),
}

# umbral fijo interno (no libre) para la salida por ruptura de la relación
_Z_STOP = 4.0
_VOL_WIN = 20
_VOL_LOOKBACK_MULT = 10


def _spread_and_z(df_a, df_b, z_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b
    mean = s.rolling(z_win, min_periods=z_win).mean()
    std = s.rolling(z_win, min_periods=z_win).std()
    z = (s - mean) / std.replace(0, np.nan)
    return s, mean, std, z


def indicators(df_a, df_b, z_win, z_in, z_out, vol_pct, max_hold):
    s, mean, std, z = _spread_and_z(df_a, df_b, z_win)

    s_ret = s.diff()
    realized_vol = s_ret.rolling(_VOL_WIN, min_periods=_VOL_WIN).std()

    vol_lookback = _VOL_WIN * _VOL_LOOKBACK_MULT
    vol_threshold = realized_vol.rolling(
        vol_lookback, min_periods=vol_lookback
    ).quantile(vol_pct / 100.0)

    calm_regime = realized_vol < vol_threshold

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    out["calm_regime"] = calm_regime
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, vol_pct, max_hold):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, vol_pct, max_hold)
    z = ind["zscore"]
    calm = ind["calm_regime"]

    valid = z.notna() & calm.notna()

    cheap = valid & calm & (z < -z_in)   # spread barato -> largo (compra A, vende B)
    rich = valid & calm & (z > z_in)     # spread caro -> corto (vende A, compra B)

    n = len(z)
    long_entries = pd.Series(False, index=z.index)
    short_entries = pd.Series(False, index=z.index)
    long_exits = pd.Series(False, index=z.index)
    short_exits = pd.Series(False, index=z.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    cheap_vals = cheap.values
    rich_vals = rich.values

    for i in range(n):
        zi = z_vals[i]

        if position == 0:
            if cheap_vals[i]:
                position = 1
                bars_in_pos = 0
                long_entries.iloc[i] = True
            elif rich_vals[i]:
                position = -1
                bars_in_pos = 0
                short_entries.iloc[i] = True
        else:
            bars_in_pos += 1
            if np.isnan(zi):
                exit_now = False
            else:
                converged = abs(zi) < z_out
                broken = abs(zi) > _Z_STOP
                timed_out = bars_in_pos >= max_hold
                exit_now = converged or broken or timed_out

            if exit_now:
                if position == 1:
                    long_exits.iloc[i] = True
                else:
                    short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits