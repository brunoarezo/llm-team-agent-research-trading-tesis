import numpy as np
import pandas as pd

PARAM_SPACE = {
    "cambio_n": (3, 20, "int"),
    "vol_win": (30, 150, "int"),
    "k_entry": (1.0, 3.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, cambio_n, vol_win, k_entry, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    delta = spread.diff(cambio_n)
    vol = delta.rolling(vol_win, min_periods=vol_win).std()

    accel_z = delta / vol

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["delta"] = delta
    out["vol"] = vol
    out["accel_z"] = accel_z
    return out


def generate_signals(df_a, df_b, cambio_n, vol_win, k_entry, hold_max):
    ind = indicators(df_a, df_b, cambio_n, vol_win, k_entry, hold_max)
    accel_z = ind["accel_z"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    az = accel_z.values
    prev_az = np.roll(az, 1)
    prev_az[0] = np.nan

    # Cruce de cero: signo actual distinto del anterior (o el anterior es nan)
    cross_zero = np.zeros(n, dtype=bool)
    for i in range(1, n):
        a_prev = prev_az[i]
        a_now = az[i]
        if np.isnan(a_prev) or np.isnan(a_now):
            continue
        if (a_prev < 0 and a_now >= 0) or (a_prev > 0 and a_now <= 0):
            cross_zero[i] = True

    position = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        val = az[i]
        if np.isnan(val):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 0:
            if val <= -k_entry:
                position = 1
                bars_in_pos = 0
                entradas_largo_arr[i] = True
            elif val >= k_entry:
                position = -1
                bars_in_pos = 0
                entradas_corto_arr[i] = True
        else:
            bars_in_pos += 1
            exit_signal = cross_zero[i] or bars_in_pos >= hold_max
            if exit_signal:
                if position == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto