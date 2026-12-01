import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_fijacion": (0, 23, "int"),
    "lookback": (20, 200, "int"),
    "umbral_z": (0.3, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def _spread_returns(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread_log = log_a - log_b
    ret_diff = spread_log.diff()
    return spread_log, ret_diff


def _fixing_series(df_a, df_b, hora_fijacion, lookback, umbral_z):
    idx = df_a.index
    spread_log, ret_diff = _spread_returns(df_a, df_b)
    hour = pd.Series(idx.hour, index=idx)

    is_fixing = hour == hora_fijacion
    d_fixing = ret_diff.where(is_fixing)

    # Serie compacta solo con los valores en las barras de fijacion (una por
    # dia habil). El shift(1) previo al rolling excluye el propio valor de la
    # barra actual: la desviacion solo usa ventanas de fijacion YA cerradas.
    d_compact = d_fixing.dropna()
    std_compact = d_compact.shift(1).rolling(lookback, min_periods=lookback).std()
    rolling_std = std_compact.reindex(idx).ffill()
    threshold = umbral_z * rolling_std

    return spread_log, ret_diff, hour, is_fixing, d_fixing, rolling_std, threshold


def indicators(df_a, df_b, hora_fijacion, lookback, umbral_z, hold_bars):
    idx = df_a.index
    spread_log, ret_diff, hour, is_fixing, d_fixing, rolling_std, threshold = _fixing_series(
        df_a, df_b, hora_fijacion, lookback, umbral_z
    )

    out = pd.DataFrame(index=idx)
    out["spread_log"] = spread_log
    out["ret_diff"] = ret_diff
    out["hour"] = hour
    out["d_fixing"] = d_fixing
    out["rolling_std_d"] = rolling_std
    out["threshold"] = threshold
    return out


def generate_signals(df_a, df_b, hora_fijacion, lookback, umbral_z, hold_bars):
    idx = df_a.index
    n = len(idx)
    spread_log, ret_diff, hour, is_fixing, d_fixing, rolling_std, threshold = _fixing_series(
        df_a, df_b, hora_fijacion, lookback, umbral_z
    )

    ret_diff_arr = ret_diff.to_numpy()
    is_fixing_arr = is_fixing.to_numpy()
    d_fixing_arr = d_fixing.to_numpy()
    threshold_arr = threshold.to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0            # 0 = plano, 1 = largo spread, -1 = corto spread
    d_entry = 0.0
    cum_ret = 0.0
    bars_held = 0

    for i in range(n):
        if state == 0:
            if is_fixing_arr[i]:
                d_val = d_fixing_arr[i]
                thr = threshold_arr[i]
                if not np.isnan(d_val) and not np.isnan(thr) and thr > 0:
                    if d_val > thr:
                        # spread se ensancho en la ventana -> esta caro -> corto spread
                        entries_short[i] = True
                        state = -1
                        d_entry = d_val
                        cum_ret = 0.0
                        bars_held = 0
                    elif d_val < -thr:
                        # spread se estrecho en la ventana -> esta barato -> largo spread
                        entries_long[i] = True
                        state = 1
                        d_entry = d_val
                        cum_ret = 0.0
                        bars_held = 0
        else:
            r = ret_diff_arr[i]
            if not np.isnan(r):
                cum_ret += r
            bars_held += 1

            retraced = False
            if state == -1 and cum_ret <= -d_entry:
                retraced = True
            elif state == 1 and cum_ret >= -d_entry:
                retraced = True

            if bars_held >= hold_bars or retraced:
                if state == -1:
                    exits_short[i] = True
                else:
                    exits_long[i] = True
                state = 0
                d_entry = 0.0
                cum_ret = 0.0
                bars_held = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short