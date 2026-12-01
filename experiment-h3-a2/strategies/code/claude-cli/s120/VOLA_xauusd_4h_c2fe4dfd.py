import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "ef_max": (0.15, 0.65, "float"),
    "pos_max": (0.15, 0.5, "float"),
    "rango_min": (0.02, 0.12, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n, ef_max, pos_max, rango_min, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Camino recorrido: suma de variaciones absolutas barra a barra sobre la ventana n.
    diff_abs = close.diff().abs()
    camino = diff_abs.rolling(n).sum()

    # Desplazamiento neto sobre la misma ventana (solo pasado: shift positivo).
    neto = (close - close.shift(n)).abs()

    # Eficiencia del movimiento: neto / camino. Cerca de 0 = puro ruido, cerca de 1 = tendencia limpia.
    eficiencia = neto / camino.replace(0, np.nan)

    # Rango recorrido (high/low) sobre la ventana, usando solo datos hasta la barra actual.
    hh = high.rolling(n).max()
    ll = low.rolling(n).min()
    rango_abs = hh - ll

    # Posición del cierre dentro del rango recorrido.
    pos = (close - ll) / rango_abs.replace(0, np.nan)

    # Amplitud relativa del rango frente al precio (para exigir rango "ancho").
    rango_rel = rango_abs / close

    # Punto medio del rango, usado como objetivo de salida si se entra en esta barra.
    mid = (hh + ll) / 2.0

    out = pd.DataFrame(
        {
            "camino": camino,
            "neto": neto,
            "eficiencia": eficiencia,
            "hh": hh,
            "ll": ll,
            "pos": pos,
            "rango_rel": rango_rel,
            "mid": mid,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, ef_max, pos_max, rango_min, hold_max):
    ind = indicators(df, n, ef_max, pos_max, rango_min, hold_max)

    eficiencia = ind["eficiencia"]
    pos = ind["pos"]
    rango_rel = ind["rango_rel"]
    mid = ind["mid"]
    close = df["close"]

    # Condición de entrada: movimiento ineficiente (sin dirección neta), precio en la
    # parte baja del rango recorrido, y rango recorrido suficientemente amplio.
    cond_entry = (eficiencia < ef_max) & (pos < pos_max) & (rango_rel > rango_min)
    cond_entry = cond_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    mid_target = np.nan

    n_bars = len(df.index)
    for i in range(n_bars):
        if in_position:
            bars_in_pos += 1
            price = close.iloc[i]
            reached_mid = (not np.isnan(mid_target)) and (price >= mid_target)
            timed_out = bars_in_pos >= hold_max
            if reached_mid or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                mid_target = np.nan
        else:
            if bool(cond_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                mid_target = mid.iloc[i]

    return entries, exits