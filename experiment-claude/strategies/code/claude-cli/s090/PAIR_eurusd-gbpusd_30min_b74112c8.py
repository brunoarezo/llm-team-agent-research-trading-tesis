import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # ventana del z-score del log-spread eurusd/gbpusd
    "umbral_z": (1.0, 3.0, "float"),  # umbral de entrada en desviaciones estandar
    "vol_ratio": (1.2, 4.0, "float"), # multiplo de la mediana de tics para considerar "expansion"
    "vol_n": (10, 60, "int"),         # ventana de la mediana de volumen (tics) por barra
    "hold_max": (10, 96, "int"),      # barras maximas en posicion antes de forzar salida
}


def indicators(df_a, df_b, ventana, umbral_z, vol_ratio, vol_n, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std

    vol_a_med = df_a["volume"].rolling(vol_n, min_periods=vol_n).median()
    vol_b_med = df_b["volume"].rolling(vol_n, min_periods=vol_n).median()

    vol_a_ratio = df_a["volume"] / vol_a_med
    vol_b_ratio = df_b["volume"] / vol_b_med

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["vol_a_ratio"] = vol_a_ratio
    out["vol_b_ratio"] = vol_b_ratio
    out["vol_a_expansion"] = vol_a_ratio >= vol_ratio
    out["vol_b_expansion"] = vol_b_ratio >= vol_ratio

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, vol_ratio, vol_n, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, vol_ratio, vol_n, hold_max)

    z = ind["zscore"]
    vol_a_ratio = ind["vol_a_ratio"]
    vol_b_ratio = ind["vol_b_ratio"]

    valid = z.notna() & vol_a_ratio.notna() & vol_b_ratio.notna()

    long_entry_raw = valid & (z < -umbral_z) & (vol_a_ratio >= vol_ratio) & (vol_b_ratio < vol_ratio)
    short_entry_raw = valid & (z > umbral_z) & (vol_b_ratio >= vol_ratio) & (vol_a_ratio < vol_ratio)

    idx = z.index
    n = len(idx)

    z_vals = z.to_numpy()
    long_entry_vals = long_entry_raw.to_numpy()
    short_entry_vals = short_entry_raw.to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        exited = False

        if position == 1:
            bars_held += 1
            crossed = (not np.isnan(zi)) and zi >= 0.0
            timed_out = bars_held >= hold_max
            if crossed or timed_out:
                exits_long[i] = True
                position = 0
                bars_held = 0
                exited = True
        elif position == -1:
            bars_held += 1
            crossed = (not np.isnan(zi)) and zi <= 0.0
            timed_out = bars_held >= hold_max
            if crossed or timed_out:
                exits_short[i] = True
                position = 0
                bars_held = 0
                exited = True

        if position == 0 and not exited:
            if long_entry_vals[i]:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif short_entry_vals[i]:
                entries_short[i] = True
                position = -1
                bars_held = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short