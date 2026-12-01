import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (20, 100, "int"),
    "lookback_retro": (10, 60, "int"),
    "k_retro": (0.2, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, ma_largo, lookback_retro, k_retro, atr_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media larga: define si la estructura de devengo (tendencia alcista) sigue intacta.
    ma = close.rolling(window=ma_largo, min_periods=ma_largo).mean()

    # ATR causal (solo con datos ya cerrados) para medir la profundidad del retroceso.
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Máximo de cierres en la ventana de retroceso (trailing, sin mirar al futuro).
    highest_close = close.rolling(window=lookback_retro, min_periods=lookback_retro).max()

    # Umbral por debajo del cual el retroceso se considera "somero" (no ruptura de estructura).
    umbral_retroceso = highest_close - k_retro * atr

    out = pd.DataFrame(index=df.index)
    out["ma_largo"] = ma
    out["atr"] = atr
    out["highest_close"] = highest_close
    out["umbral_retroceso"] = umbral_retroceso
    # hold_bars no interviene en el cálculo de indicadores continuos (es un parámetro de
    # gestión temporal de la salida), pero se declara para respetar el contrato de firmas.
    return out


def generate_signals(df, ma_largo, lookback_retro, k_retro, atr_n, hold_bars):
    ind = indicators(df, ma_largo, lookback_retro, k_retro, atr_n, hold_bars)

    close = df["close"]
    ma = ind["ma_largo"]
    umbral_retroceso = ind["umbral_retroceso"]

    giro_confirmado = close > close.shift(1)
    estructura_intacta = close > ma
    retroceso_somero = close < umbral_retroceso

    entradas_raw = (estructura_intacta & retroceso_somero & giro_confirmado).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()
    entradas_vals = entradas_raw.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            ma_valida = not np.isnan(ma_vals[i])
            salida_estructural = ma_valida and (close_vals[i] < ma_vals[i])
            salida_temporal = barras_en_posicion >= hold_bars
            if salida_estructural or salida_temporal:
                exits.iat[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entradas_vals[i]:
                entries.iat[i] = True
                en_posicion = True
                barras_en_posicion = 0

    return entries, exits