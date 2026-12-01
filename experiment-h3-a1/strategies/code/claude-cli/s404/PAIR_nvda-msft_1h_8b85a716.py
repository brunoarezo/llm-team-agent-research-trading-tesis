import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ac": (2, 10, "int"),
    "vent_vol": (20, 150, "int"),
    "vent": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (2, 10, "int"),
}


def _normalized_return(close, n_ac, vent_vol):
    log_ret = np.log(close / close.shift(1))
    r_ac = np.log(close / close.shift(n_ac))
    vol = log_ret.rolling(vent_vol).std()
    return r_ac / vol


def indicators(df_a, df_b, n_ac, vent_vol, vent, umbral_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    r_a = _normalized_return(close_a, n_ac, vent_vol)
    r_b = _normalized_return(close_b, n_ac, vent_vol)

    spread = r_a - r_b
    media = spread.rolling(vent).mean()
    desv = spread.rolling(vent).std()
    z = (spread - media) / desv

    out = pd.DataFrame(index=idx)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_ac, vent_vol, vent, umbral_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    ind = indicators(df_a, df_b, n_ac, vent_vol, vent, umbral_z, hold_max)
    z = ind["z"]

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Día de sesión regular (misma fecha calendario) para cada barra
    dates = pd.Series(idx.date, index=idx)

    z_vals = z.to_numpy()
    valid = ~np.isnan(z_vals)

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    entry_date = None

    for i in range(n):
        if not valid[i]:
            continue
        zi = z_vals[i]
        current_date = dates.iloc[i]

        if position != 0:
            bars_in_pos += 1
            # determinar si es la ultima barra de la sesion del dia de entrada
            is_last_bar_of_entry_day = (
                current_date == entry_date
                and (i == n - 1 or dates.iloc[i + 1] != entry_date)
            )
            cross_exit = False
            if position == 1 and zi >= 0:
                cross_exit = True
            elif position == -1 and zi <= 0:
                cross_exit = True

            if cross_exit or bars_in_pos >= hold_max or is_last_bar_of_entry_day:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0
                entry_date = None

        if position == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
                entry_date = current_date
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
                entry_date = current_date

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto