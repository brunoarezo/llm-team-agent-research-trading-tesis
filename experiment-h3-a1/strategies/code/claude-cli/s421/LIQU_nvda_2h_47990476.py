import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_atr": (10, 40, "int"),
    "umbral_cola": (1.0, 2.5, "float"),
    "vent_tendencia": (40, 120, "int"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, vent_atr, umbral_cola, vent_tendencia, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(vent_atr, min_periods=vent_atr).mean()

    desplazamiento_adverso = (open_ - low) / atr
    punto_medio = (high + low) / 2.0
    recupero_cola = close >= punto_medio
    media_tendencia = close.rolling(vent_tendencia, min_periods=vent_tendencia).mean()
    tendencia_alcista = close > media_tendencia

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["desplazamiento_adverso"] = desplazamiento_adverso
    out["punto_medio"] = punto_medio
    out["recupero_cola"] = recupero_cola.astype(float)
    out["media_tendencia"] = media_tendencia
    out["tendencia_alcista"] = tendencia_alcista.astype(float)

    return out


def generate_signals(df, vent_atr, umbral_cola, vent_tendencia, hold_bars):
    ind = indicators(df, vent_atr, umbral_cola, vent_tendencia, hold_bars)

    desplazamiento_prev = ind["desplazamiento_adverso"].shift(1)
    recupero_prev = ind["recupero_cola"].shift(1) > 0.5
    tendencia_prev = ind["tendencia_alcista"].shift(1) > 0.5

    señal_entrada = (
        (desplazamiento_prev > umbral_cola)
        & recupero_prev
        & tendencia_prev
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada_idx = -1
    high_entrada = np.nan

    high_arr = df["high"].values
    close_arr = df["close"].values
    señal_arr = señal_entrada.values

    for i in range(n):
        if not en_posicion:
            if señal_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada_idx = i
                high_entrada = high_arr[i]
        else:
            barras_transcurridas = i - barra_entrada_idx
            condicion_objetivo = close_arr[i] > high_entrada
            condicion_tiempo = barras_transcurridas >= hold_bars
            if condicion_objetivo or condicion_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada_idx = -1
                high_entrada = np.nan

    return entries, exits