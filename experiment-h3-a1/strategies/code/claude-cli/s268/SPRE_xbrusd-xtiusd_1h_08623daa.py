import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (100, 400, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (24, 240, "int"),
    "vol_pct_min": (0.2, 0.8, "float"),
}

# Ventana horaria americana fija (UTC) donde ocurre el flujo de cobertura
# de refinería / gestor de índice de materias primas.
AMERICAN_START_HOUR = 13
AMERICAN_END_HOUR = 21

# Ruptura estructural del diferencial logístico (p. ej. interrupción de
# oleoducto). Umbral fijo, no libre, para no confundirlo con entry_z.
STOP_Z = 5.0

VOL_WINDOW = 500


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_pct_min):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    s = log_a - log_b
    mean_s = s.rolling(lookback, min_periods=lookback).mean()
    std_s = s.rolling(lookback, min_periods=lookback).std(ddof=0)
    z = (s - mean_s) / std_s

    # Percentil (causal) de la desviación actual dentro de las últimas
    # VOL_WINDOW barras: exige que el diferencial esté "vivo" antes de operar.
    def _rank_last(x):
        return (x <= x[-1]).mean()

    vol_percentile = std_s.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).apply(
        _rank_last, raw=True
    )

    hour = pd.Series(s.index.hour, index=s.index)
    in_session = ((hour >= AMERICAN_START_HOUR) & (hour < AMERICAN_END_HOUR)).astype(float)

    out = pd.DataFrame(
        {
            "spread": s,
            "mean_spread": mean_s,
            "std_spread": std_s,
            "zscore": z,
            "vol_percentile": vol_percentile,
            "in_session": in_session,
        },
        index=s.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_pct_min):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_pct_min)

    z_vals = ind["zscore"].to_numpy()
    vol_vals = ind["vol_percentile"].to_numpy()
    session_vals = ind["in_session"].to_numpy() > 0.5

    n = len(z_vals)
    valid = ~np.isnan(z_vals) & ~np.isnan(vol_vals)

    raw_long_entry = valid & session_vals & (vol_vals >= vol_pct_min) & (z_vals < -entry_z)
    raw_short_entry = valid & session_vals & (vol_vals >= vol_pct_min) & (z_vals > entry_z)

    # Arrays propios y con dtype fijo (no vistas de pandas/numpy read-only)
    # para evitar "assignment destination is read-only" al escribir por índice.
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entry_idx = -1

    for i in range(n):
        if position == 0:
            if raw_long_entry[i]:
                entries_long[i] = True
                position = 1
                entry_idx = i
            elif raw_short_entry[i]:
                entries_short[i] = True
                position = -1
                entry_idx = i
        else:
            zi = z_vals[i]
            if np.isnan(zi):
                continue
            bars_held = i - entry_idx
            should_exit = (
                (abs(zi) < exit_z)
                or (bars_held >= hold_max)
                or (abs(zi) > STOP_Z)
            )
            if should_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                entry_idx = -1

    idx = ind.index
    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short