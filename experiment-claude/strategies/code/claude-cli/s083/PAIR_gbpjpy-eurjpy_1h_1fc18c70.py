import pandas as pd
import numpy as np
import math

# Periodo fijo (no libre) para el ATR usado en el filtro de asimetria de rango.
# No es un parametro optimizable: es un detalle de normalizacion estandar.
_ATR_PERIOD = 14

PARAM_SPACE = {
    "z_win": (20, 200, "int"),      # ventana para media/desv. del log-spread
    "z_in": (1.0, 3.0, "float"),    # umbral de entrada en |z|
    "z_out": (0.1, 1.5, "float"),   # umbral de salida en |z|
    "asym_mult": (1.0, 4.0, "float"),  # multiplicador de asimetria de rango
    "hold_max": (5, 100, "int"),    # barras maximas en posicion
}

# Convencion de instrumentos (segun el orden dado en la idea):
#   df_a -> gbpjpy
#   df_b -> eurjpy


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df_a, df_b, z_win, z_in, z_out, asym_mult, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_spread = np.log(a["close"]) - np.log(b["close"])
    spread_mean = log_spread.rolling(z_win, min_periods=z_win).mean()
    spread_std = log_spread.rolling(z_win, min_periods=z_win).std(ddof=0)
    z = (log_spread - spread_mean) / spread_std

    range_a = a["high"] - a["low"]
    range_b = b["high"] - b["low"]

    atr_a = _true_range(a).rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()
    atr_b = _true_range(b).rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    norm_range_a = range_a / atr_a
    norm_range_b = range_b / atr_b

    # asimetria: cuanto mas rango relativo tiene gbpjpy frente a eurjpy
    asym_ratio = norm_range_a / norm_range_b
    asym_condition = asym_ratio > asym_mult

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "z": z,
            "range_a": range_a,
            "range_b": range_b,
            "atr_a": atr_a,
            "atr_b": atr_b,
            "norm_range_a": norm_range_a,
            "norm_range_b": norm_range_b,
            "asym_ratio": asym_ratio,
            "asym_condition": asym_condition,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, asym_mult, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, asym_mult, hold_max)
    idx = ind.index
    n = len(idx)

    # Copias explicitas a arrays numpy propios y escribibles (evita el
    # "assignment destination is read-only" que aparece si se intenta mutar
    # un array derivado de un broadcast/vista de pandas o numpy).
    z_vals = ind["z"].to_numpy(dtype="float64", copy=True)
    asym_vals = ind["asym_condition"].to_numpy(dtype="bool", copy=True)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valid_z = not math.isnan(zi)
        asym_i = bool(asym_vals[i])

        if position == 0:
            if valid_z and asym_i and zi < -z_in:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif valid_z and asym_i and zi > z_in:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            hit_z_out = valid_z and abs(zi) < z_out
            hit_time = bars_in_pos >= hold_max

            if position == 1 and (hit_z_out or hit_time):
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (hit_z_out or hit_time):
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx, name="entries_long")
    exits_long = pd.Series(exits_long, index=idx, name="exits_long")
    entries_short = pd.Series(entries_short, index=idx, name="entries_short")
    exits_short = pd.Series(exits_short, index=idx, name="exits_short")

    return entries_long, exits_long, entries_short, exits_short