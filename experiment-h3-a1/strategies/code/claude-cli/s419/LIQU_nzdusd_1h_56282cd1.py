import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (0, 23, "int"),
    "ancho_ventana": (2, 6, "int"),
    "n_barras": (2, 5, "int"),
    "umbral_despl": (0.5, 3.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def _hours_in_window(hora_inicio, ancho_ventana):
    return [(hora_inicio + i) % 24 for i in range(ancho_ventana)]


def indicators(df, hora_inicio, ancho_ventana, n_barras, umbral_despl, hold_bars):
    close = df["close"]

    ret1 = close.pct_change()
    vol100 = ret1.rolling(window=100, min_periods=100).std()

    # retorno acumulado de las ultimas n_barras barras cerradas (sin usar la barra futura)
    close_shift = close.shift(n_barras)
    ret_n = (close - close_shift) / close_shift

    desplazamiento_normalizado = ret_n / vol100

    hours = pd.Series(df.index.hour, index=df.index)
    ventana_horaria = hours.isin(_hours_in_window(hora_inicio, ancho_ventana)).astype(float)

    # referencia de precio previo a la secuencia de desplazamiento (para la salida anticipada)
    close_ref = close.shift(n_barras)

    out = pd.DataFrame(
        {
            "ret1": ret1,
            "vol100": vol100,
            "ret_n": ret_n,
            "desplazamiento_normalizado": desplazamiento_normalizado,
            "ventana_horaria": ventana_horaria,
            "close_ref": close_ref,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_inicio, ancho_ventana, n_barras, umbral_despl, hold_bars):
    ind = indicators(df, hora_inicio, ancho_ventana, n_barras, umbral_despl, hold_bars)
    close = df["close"]

    desplazamiento_normalizado = ind["desplazamiento_normalizado"]
    ventana_horaria = ind["ventana_horaria"] > 0.5
    close_ref = ind["close_ref"]

    entradas_raw = ventana_horaria & (desplazamiento_normalizado < -umbral_despl)
    entradas_raw = entradas_raw.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entradas_raw.to_numpy())
    close_vals = close.to_numpy()
    ref_vals = close_ref.to_numpy()

    en_posicion_hasta = -1  # indice hasta el cual ya hay una posicion abierta (evita solapar entradas)

    for i in entry_idx:
        if i <= en_posicion_hasta:
            continue
        entradas.iloc[i] = True

        nivel_recuperacion = ref_vals[i]
        salida_idx = min(i + hold_bars, n - 1)

        if not math.isnan(nivel_recuperacion):
            for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
                if close_vals[j] >= nivel_recuperacion:
                    salida_idx = j
                    break

        salidas.iloc[salida_idx] = True
        en_posicion_hasta = salida_idx

    return entradas, salidas