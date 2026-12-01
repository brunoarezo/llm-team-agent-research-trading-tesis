import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_rango": (6, 24, "int"),
    "pct_cierre": (0.4, 0.8, "float"),
    "hora_inicio": (10, 16, "int"),
    "ancho_ventana": (2, 6, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, ventana_rango, pct_cierre, hora_inicio, ancho_ventana, hold_bars):
    low_prev_min = df["low"].shift(1).rolling(window=ventana_rango, min_periods=ventana_rango).min()
    high_prev_max = df["high"].shift(1).rolling(window=ventana_rango, min_periods=ventana_rango).max()

    rango_barra = (df["high"] - df["low"]).replace(0, np.nan)
    pos_cierre = (df["close"] - df["low"]) / rango_barra

    hora = pd.Series(df.index.hour, index=df.index)
    hora_fin = (hora_inicio + ancho_ventana) % 24
    if hora_fin > hora_inicio:
        en_ventana = (hora >= hora_inicio) & (hora < hora_fin)
    else:
        en_ventana = (hora >= hora_inicio) | (hora < hora_fin)

    barrio_minimo = df["low"] < low_prev_min
    cierre_recupero = df["close"] > low_prev_min
    cierre_fuerte = pos_cierre >= pct_cierre

    out = pd.DataFrame(index=df.index)
    out["low_prev_min"] = low_prev_min
    out["high_prev_max"] = high_prev_max
    out["pos_cierre"] = pos_cierre
    out["en_ventana"] = en_ventana.astype(float)
    out["barrio_minimo"] = barrio_minimo.astype(float)
    out["cierre_recupero"] = cierre_recupero.astype(float)
    out["cierre_fuerte"] = cierre_fuerte.astype(float)

    return out


def generate_signals(df, ventana_rango, pct_cierre, hora_inicio, ancho_ventana, hold_bars):
    ind = indicators(df, ventana_rango, pct_cierre, hora_inicio, ancho_ventana, hold_bars)

    señal = (
        (ind["barrio_minimo"] > 0)
        & (ind["cierre_recupero"] > 0)
        & (ind["cierre_fuerte"] > 0)
        & (ind["en_ventana"] > 0)
    ).fillna(False)

    entradas = señal.copy()

    n = len(df)
    salidas = pd.Series(False, index=df.index)
    high_prev_max = ind["high_prev_max"].to_numpy()
    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()
    señal_idx = np.flatnonzero(señal.to_numpy())

    salidas_arr = np.zeros(n, dtype=bool)

    for i in señal_idx:
        objetivo = high_prev_max[i]
        low_señal = low_vals[i]
        limite = min(n - 1, i + hold_bars)
        salida_idx = limite

        for j in range(i + 1, limite + 1):
            if not np.isnan(objetivo) and close_vals[j] > objetivo:
                salida_idx = j
                break
            if close_vals[j] < low_señal:
                salida_idx = j
                break

        salidas_arr[salida_idx] = True

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas