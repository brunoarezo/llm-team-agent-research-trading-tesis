import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_rapida": (5, 50, "int"),
    "ventana_lenta": (60, 200, "int"),
    "pendiente_lookback": (3, 30, "int"),
    "trail_pct": (0.03, 0.25, "float"),
}


def indicators(df, ventana_rapida, ventana_lenta, pendiente_lookback, trail_pct):
    close = df["close"]

    ma_rapida = close.rolling(window=ventana_rapida, min_periods=ventana_rapida).mean()
    ma_lenta = close.rolling(window=ventana_lenta, min_periods=ventana_lenta).mean()
    pendiente_lenta = ma_lenta - ma_lenta.shift(pendiente_lookback)

    max_desde_entrada = close.cummax()

    out = pd.DataFrame(index=df.index)
    out["ma_rapida"] = ma_rapida
    out["ma_lenta"] = ma_lenta
    out["pendiente_lenta"] = pendiente_lenta
    out["close"] = close
    out["max_desde_entrada_aprox"] = max_desde_entrada
    out["trail_level_aprox"] = max_desde_entrada * (1 - trail_pct)

    return out


def generate_signals(df, ventana_rapida, ventana_lenta, pendiente_lookback, trail_pct):
    close = df["close"]

    ma_rapida = close.rolling(window=ventana_rapida, min_periods=ventana_rapida).mean()
    ma_lenta = close.rolling(window=ventana_lenta, min_periods=ventana_lenta).mean()
    pendiente_lenta = ma_lenta - ma_lenta.shift(pendiente_lookback)

    cruce_alcista = ma_rapida > ma_lenta
    pendiente_positiva = pendiente_lenta > 0
    precio_sobre_rapida = close > ma_rapida

    entradas = (cruce_alcista & pendiente_positiva & precio_sobre_rapida).fillna(False)
    entradas = entradas.copy()
    entradas.iloc[:] = entradas.values

    cruce_bajista = (ma_rapida < ma_lenta).fillna(False)

    n = len(close)
    close_vals = close.to_numpy(copy=True)
    cruce_bajista_vals = cruce_bajista.to_numpy(copy=True)
    entradas_vals = entradas.to_numpy(copy=True)

    salidas_vals = np.zeros(n, dtype=bool)

    en_posicion = False
    max_desde_entrada = -np.inf

    for i in range(n):
        if en_posicion:
            if close_vals[i] > max_desde_entrada:
                max_desde_entrada = close_vals[i]

            trail_stop = max_desde_entrada * (1 - trail_pct)
            salida = bool(cruce_bajista_vals[i] or (close_vals[i] < trail_stop))

            if salida:
                salidas_vals[i] = True
                en_posicion = False
                max_desde_entrada = -np.inf
                continue

        if (not en_posicion) and entradas_vals[i]:
            en_posicion = True
            max_desde_entrada = close_vals[i]

    salidas = pd.Series(salidas_vals, index=df.index)

    return entradas, salidas