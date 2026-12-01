import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ref": (5, 60, "int"),
    "ratio_tics": (0.3, 1.5, "float"),
    "frac_rango": (0.0, 0.6, "float"),
    "hold_max": (8, 40, "int"),
}


def indicators(df, n_ref, ratio_tics, frac_rango, hold_max):
    idx = df.index
    hour = idx.hour

    # Bloque horario de cierre / apertura de la sesion de contado: se fija por la hora
    # del propio indice de la serie (no se optimiza, no depende de estadisticos futuros).
    close_hour = 15
    open_hour = 9

    is_close_bar = pd.Series(hour == close_hour, index=idx)
    is_open_bar = pd.Series(hour == open_hour, index=idx)

    day_key = pd.Series(idx.normalize(), index=idx)

    # Rango del dia acumulado de forma causal (cummax/cummin solo miran hacia atras
    # dentro del propio dia, nunca barras futuras).
    day_high = df.groupby(day_key)["high"].cummax()
    day_low = df.groupby(day_key)["low"].cummin()
    day_range = day_high - day_low

    close_range_frac = (df["close"] - day_low) / day_range.replace(0.0, np.nan)
    close_range_frac = close_range_frac.fillna(1.0)

    # Volumen de tics (proxy) solo en las barras de cierre de sesion. La mediana de
    # referencia se calcula de forma causal sobre la subserie de barras de cierre
    # pasadas (rolling estandar, sin center=True, sin shift negativo).
    close_vol = df["volume"].where(is_close_bar)
    close_vol_only = close_vol.dropna()
    n_ref_int = int(n_ref)
    median_close_vol_only = close_vol_only.rolling(
        window=n_ref_int, min_periods=max(3, n_ref_int // 2)
    ).median()
    median_close_vol = median_close_vol_only.reindex(idx)

    vol_ratio = df["volume"] / median_close_vol

    filtro_actividad = vol_ratio < ratio_tics
    filtro_rango = close_range_frac > frac_rango

    entry_raw = is_close_bar & filtro_actividad.fillna(False) & filtro_rango.fillna(False)

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["is_close_bar"] = is_close_bar.astype(int)
    out["is_open_bar"] = is_open_bar.astype(int)
    out["day_high"] = day_high
    out["day_low"] = day_low
    out["day_range"] = day_range
    out["close_range_frac"] = close_range_frac
    out["median_close_vol"] = median_close_vol
    out["vol_ratio"] = vol_ratio
    out["entry_raw"] = entry_raw.astype(int)
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, n_ref, ratio_tics, frac_rango, hold_max):
    ind = indicators(df, n_ref, ratio_tics, frac_rango, hold_max)

    entry_raw = ind["entry_raw"].astype(bool).to_numpy()
    is_open_bar = ind["is_open_bar"].astype(bool).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    hm = int(hold_max)

    for i in range(n):
        if in_position:
            bars_held += 1
            if is_open_bar[i] or bars_held >= hm:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if (not in_position) and entry_raw[i]:
            entries_arr[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits