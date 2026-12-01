import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "zwin": (10, 100, "int"),        # ventana para media/desv del spread (base del z-score)
    "vol_win": (20, 200, "int"),     # ventana para la mediana histórica de la volatilidad del spread
    "zin": (1.0, 3.0, "float"),      # umbral de z-score para entrar en la dislocación
    "zout": (0.1, 1.0, "float"),     # umbral de z-score (en valor absoluto) para cerrar por reversión
    "hold_max": (10, 100, "int"),    # barras máximas en posición antes de forzar el cierre
}


def _spread_and_z(df_a, df_b, zwin, vol_win):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(a) - np.log(b)
    mean = spread.rolling(zwin, min_periods=zwin).mean()
    std = spread.rolling(zwin, min_periods=zwin).std()

    z = (spread - mean) / std
    z = z.replace([np.inf, -np.inf], np.nan)

    # Actividad: la desviación típica reciente supera su propia mediana histórica
    # (calculada solo con datos pasados, sin centrar), señal de flujo de liquidación.
    vol_ref = std.rolling(vol_win, min_periods=vol_win).median()
    vol_active = std > vol_ref

    return idx, spread, mean, std, z, vol_ref, vol_active


def indicators(df_a, df_b, zwin, vol_win, zin, zout, hold_max):
    idx, spread, mean, std, z, vol_ref, vol_active = _spread_and_z(df_a, df_b, zwin, vol_win)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["z"] = z
    out["vol_ref"] = vol_ref
    out["vol_active"] = vol_active.astype(float)
    out["z_entry_upper"] = float(zin)
    out["z_entry_lower"] = -float(zin)
    out["z_exit_upper"] = float(zout)
    out["z_exit_lower"] = -float(zout)
    out["hold_max"] = float(hold_max)

    return out


def generate_signals(df_a, df_b, zwin, vol_win, zin, zout, hold_max):
    idx, spread, mean, std, z, vol_ref, vol_active = _spread_and_z(df_a, df_b, zwin, vol_win)

    n = len(idx)
    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    active_vals = vol_active.to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if not np.isfinite(zi):
            continue
        active = bool(active_vals[i])

        if position == 0:
            if zi < -zin and active:
                long_entries[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > zin and active:
                short_entries[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < zout or bars_in_pos >= hold_max:
                long_exits[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < zout or bars_in_pos >= hold_max:
                short_exits[i] = True
                position = 0
                bars_in_pos = 0

    long_entries = pd.Series(long_entries, index=idx)
    long_exits = pd.Series(long_exits, index=idx)
    short_entries = pd.Series(short_entries, index=idx)
    short_exits = pd.Series(short_exits, index=idx)

    return long_entries, long_exits, short_entries, short_exits