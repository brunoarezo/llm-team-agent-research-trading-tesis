import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bajistas": (3, 6, "int"),
    "k_atr": (0.5, 2.5, "float"),
    "atr_n": (7, 21, "int"),
    "ma_largo": (30, 120, "int"),
    "hold_max": (4, 20, "int"),
}


def indicators(df, n_bajistas, k_atr, atr_n, ma_largo, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # ATR clásico (Wilder simplificado con media móvil simple sobre TR)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Media móvil larga de estructura
    ma_larga = close.rolling(ma_largo, min_periods=ma_largo).mean()

    # Racha de cierres consecutivos bajistas (close < close.shift(1))
    down_bar = (close < prev_close).astype(int)
    # Contador de racha: se reinicia a 0 cuando down_bar es 0
    racha = down_bar.groupby((down_bar == 0).cumsum()).cumsum()

    # Retorno acumulado de la racha vigente: close actual vs close previo
    # al inicio de la secuencia bajista (n_bajistas barras atrás de forma dinámica).
    # Para exponerlo como indicador continuo usamos una ventana fija de n_bajistas
    # barras: retorno acumulado de las últimas n_bajistas barras cerradas.
    close_inicio = close.shift(n_bajistas)
    retorno_acumulado = (close - close_inicio) / close_inicio

    # ATR de referencia: medido en la barra anterior al inicio de la secuencia
    atr_ref = atr.shift(n_bajistas)

    umbral_caida = -k_atr * (atr_ref / close_inicio)

    # Punto medio del recorrido del impulso: close previo al inicio de la
    # secuencia menos la mitad de la caída acumulada (en precio, no en %).
    caida_precio = close_inicio - close  # positivo si cayó
    punto_medio_recuperacion = close_inicio - (caida_precio / 2.0)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma_larga"] = ma_larga
    out["racha_bajista"] = racha
    out["retorno_acumulado"] = retorno_acumulado
    out["umbral_caida"] = umbral_caida
    out["punto_medio_recuperacion"] = punto_medio_recuperacion
    out["close_inicio_secuencia"] = close_inicio
    return out


def generate_signals(df, n_bajistas, k_atr, atr_n, ma_largo, hold_max):
    close = df["close"]
    ind = indicators(df, n_bajistas, k_atr, atr_n, ma_largo, hold_max)

    racha = ind["racha_bajista"]
    retorno_acumulado = ind["retorno_acumulado"]
    umbral_caida = ind["umbral_caida"]
    ma_larga = ind["ma_larga"]
    punto_medio = ind["punto_medio_recuperacion"]

    condicion_racha = racha >= n_bajistas
    condicion_impulso = retorno_acumulado < umbral_caida
    condicion_estructura = close > ma_larga

    valido = condicion_racha & condicion_impulso & condicion_estructura & umbral_caida.notna() & ma_larga.notna()

    entries = valido.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    punto_medio_vals = punto_medio.to_numpy()

    en_posicion_hasta = -1  # índice hasta el cual ya hay una posición abierta activa (para no solapar)

    for i in entry_idx:
        if i <= en_posicion_hasta:
            # ya hay una posición abierta que cubre esta barra; no se abre otra
            continue

        objetivo = punto_medio_vals[i]
        limite = min(i + hold_max, n - 1)

        salida_idx = None
        for j in range(i + 1, limite + 1):
            if not math.isnan(objetivo) and close_vals[j] >= objetivo:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite

        exits.iloc[salida_idx] = True
        en_posicion_hasta = salida_idx

    return entries, exits