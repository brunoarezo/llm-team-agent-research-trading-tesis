import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_tend": (30, 150, "int"),
    "vent_pull": (4, 20, "int"),
    "umbral_rsi": (30, 55, "float"),
    "mult_atr": (0.5, 1.5, "float"),
    "hold_bars": (4, 25, "int"),
}


def _rsi(close, periodo):
    delta = close.diff()
    ganancia = delta.clip(lower=0.0)
    perdida = (-delta).clip(lower=0.0)
    media_ganancia = ganancia.ewm(alpha=1.0 / periodo, adjust=False, min_periods=periodo).mean()
    media_perdida = perdida.ewm(alpha=1.0 / periodo, adjust=False, min_periods=periodo).mean()
    rs = media_ganancia / media_perdida.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(media_perdida != 0.0, 100.0)
    return rsi


def _atr(high, low, close, periodo):
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo).mean()


def indicators(df, vent_tend, vent_pull, umbral_rsi, mult_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media_tend = close.rolling(vent_tend).mean()
    media_pull = close.rolling(vent_pull).mean()
    media_tend_prev = media_tend.shift(vent_tend)
    pendiente_tend = media_tend - media_tend_prev

    rsi_pull = _rsi(close, vent_pull)
    atr_pull = _atr(high, low, close, vent_pull)
    atr_tend = _atr(high, low, close, vent_tend)

    out = pd.DataFrame(index=df.index)
    out["media_tend"] = media_tend
    out["media_pull"] = media_pull
    out["pendiente_tend"] = pendiente_tend
    out["rsi_pull"] = rsi_pull
    out["atr_pull"] = atr_pull
    out["atr_tend"] = atr_tend
    out["atr_umbral"] = atr_tend * mult_atr
    return out


def generate_signals(df, vent_tend, vent_pull, umbral_rsi, mult_atr, hold_bars):
    close = df["close"]
    ind = indicators(df, vent_tend, vent_pull, umbral_rsi, mult_atr, hold_bars)

    media_tend = ind["media_tend"]
    media_pull = ind["media_pull"]
    pendiente_tend = ind["pendiente_tend"]
    rsi_pull = ind["rsi_pull"]
    atr_pull = ind["atr_pull"]
    atr_umbral = ind["atr_umbral"]

    tendencia_alcista = (close > media_tend) & (pendiente_tend > 0.0)
    retroceso = (close < media_pull) | (rsi_pull < umbral_rsi)
    vol_contenida = atr_pull < atr_umbral

    condicion_entrada = tendencia_alcista & retroceso & vol_contenida
    condicion_entrada = condicion_entrada.fillna(False)

    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    cond_arr = condicion_entrada.to_numpy()
    close_arr = close.to_numpy()
    media_pull_arr = media_pull.to_numpy()
    media_tend_arr = media_tend.to_numpy()

    n = len(df)
    for i in range(n):
        if not en_posicion:
            if cond_arr[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            resolvio_retroceso = close_arr[i] > media_pull_arr[i] if not np.isnan(media_pull_arr[i]) else False
            rompio_tendencia = close_arr[i] < media_tend_arr[i] if not np.isnan(media_tend_arr[i]) else False
            tiempo_agotado = barras_en_posicion >= hold_bars

            if resolvio_retroceso or rompio_tendencia or tiempo_agotado:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entradas, salidas