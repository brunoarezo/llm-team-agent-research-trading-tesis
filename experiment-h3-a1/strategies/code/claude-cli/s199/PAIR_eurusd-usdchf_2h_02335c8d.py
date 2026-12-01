import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # ventana para media/desv del log-producto (z-score)
    "z_entrada": (1.0, 3.0, "float"), # umbral de |z| para abrir posicion
    "z_salida": (0.1, 1.5, "float"),  # umbral de |z| para cerrar posicion
    "rango_n": (5, 60, "int"),        # ventana del rango verdadero medio (filtro de expansion)
    "hold_max": (5, 100, "int"),      # barras maximas en posicion antes de salir por tiempo
}


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return df_a.loc[idx], df_b.loc[idx]


def indicators(df_a, df_b, ventana, z_entrada, z_salida, rango_n, hold_max):
    """
    df_a = eurusd, df_b = usdchf.
    Construye el eurchf sintetico como log-producto (el dolar se cancela) y
    su z-score, mas el filtro de expansion de rango sobre eurusd.
    """
    a, b = _alinear(df_a, df_b)

    # Spread sintetico (log-producto): s = log(eurusd) + log(usdchf) ~ log(eurchf)
    s = np.log(a["close"]) + np.log(b["close"])
    media = s.rolling(ventana, min_periods=ventana).mean()
    sigma = s.rolling(ventana, min_periods=ventana).std()
    z = (s - media) / sigma

    # Rango verdadero de eurusd, causal (usa el cierre previo, nunca futuro)
    prev_close = a["close"].shift(1)
    tr = pd.concat(
        [
            a["high"] - a["low"],
            (a["high"] - prev_close).abs(),
            (a["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    rango_medio = tr.rolling(rango_n, min_periods=rango_n).mean()
    ventana_larga = rango_n * 5
    rango_mediana = rango_medio.rolling(ventana_larga, min_periods=ventana_larga).median()
    expansion = rango_medio > rango_mediana

    out = pd.DataFrame(
        {
            "s": s,
            "media": media,
            "sigma": sigma,
            "z": z,
            "tr": tr,
            "rango_medio": rango_medio,
            "rango_mediana": rango_mediana,
            "expansion": expansion,
        },
        index=a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, rango_n, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, rango_n, hold_max)
    idx = ind.index
    z_vals = ind["z"].values
    exp_vals = ind["expansion"].values

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0   # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if not np.isfinite(zi):
            continue
        expi = bool(exp_vals[i]) if exp_vals[i] == exp_vals[i] else False  # descarta NaN

        if position == 0:
            # Spread barato: comprar eurusd, vender usdchf
            if zi < -z_entrada and expi:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            # Spread caro: vender eurusd, comprar usdchf
            elif zi > z_entrada and expi:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir = (abs(zi) < z_salida) or (bars_in_pos >= hold_max)
            if salir:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto