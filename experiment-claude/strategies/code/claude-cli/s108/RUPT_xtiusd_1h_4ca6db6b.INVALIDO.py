import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (10, 60, "int"),      # ancho del bloque para medir el canal de compresión
    "atr_n": (5, 30, "int"),        # periodo del ATR de fondo (volatilidad "normal")
    "comp_mult": (0.3, 2.5, "float"),  # umbral: canal < comp_mult * ATR => compresión
    "vol_mult": (1.0, 3.0, "float"),   # umbral: volumen de ruptura > vol_mult * media
    "salida_n": (5, 40, "int"),     # lookback del trailing de salida (y base del límite temporal)
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, comp_n, atr_n, comp_mult, vol_mult, salida_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # ATR causal: usa solo información hasta la barra actual
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Canal del bloque (rolling causal, sin excluir todavía la barra actual)
    canal_alto = high.rolling(comp_n, min_periods=comp_n).max()
    canal_bajo = low.rolling(comp_n, min_periods=comp_n).min()
    channel_width = canal_alto - canal_bajo

    # Ratio de compresión: anchura del bloque relativa al ATR de fondo
    width_ratio = channel_width / atr.replace(0, np.nan)

    # Actividad de tics: volumen relativo a su media reciente
    avg_volume = volume.rolling(comp_n, min_periods=comp_n).mean()
    volume_ratio = volume / avg_volume.replace(0, np.nan)

    # Nivel de salida por trailing (causal)
    salida_nivel = low.rolling(salida_n, min_periods=salida_n).min()

    out = pd.DataFrame(
        {
            "atr": atr,
            "canal_alto": canal_alto,
            "canal_bajo": canal_bajo,
            "channel_width": channel_width,
            "width_ratio": width_ratio,
            "avg_volume": avg_volume,
            "volume_ratio": volume_ratio,
            "salida_nivel": salida_nivel,
        },
        index=df.index,
    )
    return out


def generate_signals(df, comp_n, atr_n, comp_mult, vol_mult, salida_n):
    ind = indicators(df, comp_n, atr_n, comp_mult, vol_mult, salida_n)
    close = df["close"]
    volume = df["volume"]

    # Todo lo que define la condición de entrada se evalúa "hasta t-1":
    # el canal, la compresión y la media de volumen se desplazan una barra
    # para que la propia ruptura de la barra t no contamine su propio filtro
    # (si el canal incluyera la barra t, romper el máximo sería casi
    # imposible por construcción: el máximo se movería junto con el precio).
    canal_alto_prev = ind["canal_alto"].shift(1)
    canal_bajo_prev = ind["canal_bajo"].shift(1)
    atr_prev = ind["atr"].shift(1)
    avg_volume_prev = ind["avg_volume"].shift(1)

    width_prev = canal_alto_prev - canal_bajo_prev
    compresion = width_prev < (comp_mult * atr_prev)

    ruptura = close > canal_alto_prev
    salto_volumen = volume > (vol_mult * avg_volume_prev)

    entradas_raw = (compresion & ruptura & salto_volumen).fillna(False).to_numpy()

    # Nivel de salida por trailing: mínimo de las salida_n barras previas,
    # sin incluir la barra actual.
    salida_nivel_prev = ind["salida_nivel"].shift(1)
    salida_trailing = (close < salida_nivel_prev).fillna(False).to_numpy()

    n = len(df)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    # Límite temporal de la operación: derivado de salida_n (no es un
    # parámetro libre adicional, salida_n ya gobierna tanto el trailing
    # como este límite) para no exceder los 5 parámetros permitidos.
    hold_max = max(int(salida_n * 6), 10)

    en_posicion = False
    barras_en_pos = 0
    for i in range(n):
        if not en_posicion:
            if entradas_raw[i]:
                en_posicion = True
                barras_en_pos = 0
                entradas[i] = True
        else:
            barras_en_pos += 1
            if salida_trailing[i] or barras_en_pos >= hold_max:
                salidas[i] = True
                en_posicion = False

    entries = pd.Series(entradas, index=df.index)
    exits = pd.Series(salidas, index=df.index)
    return entries, exits