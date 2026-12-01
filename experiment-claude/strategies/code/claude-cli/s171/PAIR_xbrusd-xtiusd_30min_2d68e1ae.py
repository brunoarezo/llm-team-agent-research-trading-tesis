import numpy as np
import pandas as pd

# Ventana horaria fija (solapamiento Londres-Nueva York), en horas UTC.
# No es un parámetro libre: la franja se ancla con hora_ini y dura siempre
# WINDOW_HOURS horas, que es el rango típico de solapamiento de profundidad
# entre los dos libros.
WINDOW_HOURS = 4

PARAM_SPACE = {
    "lookback_n": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.05, 0.5, "float"),
    "hold_max": (2, 30, "int"),
    "hora_ini": (6, 16, "int"),
}


def _spread_zscore(df_a, df_b, lookback_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(df_a.index.union(df_b.index)).sort_index()
    spread = spread.loc[df_a.index]

    spread_mean = spread.rolling(window=lookback_n, min_periods=lookback_n).mean()
    spread_std = spread.rolling(window=lookback_n, min_periods=lookback_n).std()

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)
    return spread, spread_mean, spread_std, zscore


def _in_window_mask(index, hora_ini):
    hour = index.hour
    hora_fin = (hora_ini + WINDOW_HOURS) % 24
    if hora_fin > hora_ini:
        return (hour >= hora_ini) & (hour < hora_fin)
    else:
        # franja que cruza medianoche
        return (hour >= hora_ini) | (hour < hora_fin)


def indicators(df_a, df_b, lookback_n, entry_z, exit_z, hold_max, hora_ini):
    spread, spread_mean, spread_std, zscore = _spread_zscore(df_a, df_b, lookback_n)
    in_window = pd.Series(_in_window_mask(df_a.index, hora_ini), index=df_a.index)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "in_window": in_window,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback_n, entry_z, exit_z, hold_max, hora_ini):
    ind = indicators(df_a, df_b, lookback_n, entry_z, exit_z, hold_max, hora_ini)
    zscore = ind["zscore"]
    in_window = ind["in_window"]

    n = len(df_a.index)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = zscore.to_numpy()
    win_vals = in_window.to_numpy()

    for i in range(n):
        z = z_vals[i]
        w = bool(win_vals[i])

        if position == 0:
            if np.isnan(z) or not w:
                continue
            if z <= -entry_z:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif z >= entry_z:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            z_is_valid = not np.isnan(z)
            mean_reverted = z_is_valid and abs(z) < exit_z
            time_up = bars_in_pos >= hold_max
            session_over = not w

            if mean_reverted or time_up or session_over:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0

    idx = df_a.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )