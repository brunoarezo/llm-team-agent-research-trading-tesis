import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "racha_min": (2, 7, "int"),
    "atr_len": (10, 50, "int"),
    "caida_atr_min": (0.3, 2.5, "float"),
    "sma_len": (50, 400, "int"),
    "recupera_frac": (0.2, 0.9, "float"),
}

HOLD_MAX = 10
DEBILIDAD_UMBRAL = 0.40
EPS = 1e-9


def indicators(df, racha_min, atr_len, caida_atr_min, sma_len, recupera_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Debilidad de la barra: cierre cerca del mínimo => valor bajo
    debilidad = (close - low) / (high - low + EPS)
    debil_barra = debilidad < DEBILIDAD_UMBRAL

    # Racha de barras consecutivas con debilidad (sin usar info futura)
    grp = (~debil_barra).cumsum()
    racha = debil_barra.groupby(grp).cumsum()

    # ATR clasico (true range con shift previo)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # Close de hace "racha" barras atras (cuanto tiempo ha durado la racha)
    racha_int = racha.astype(int)
    idx_pos = np.arange(len(close))
    idx_atras = idx_pos - racha_int.values
    idx_atras_clip = np.clip(idx_atras, 0, len(close) - 1)
    close_vals = close.values
    close_hace_racha = pd.Series(close_vals[idx_atras_clip], index=close.index)
    # invalidar donde no hay suficiente historia
    close_hace_racha = close_hace_racha.where(idx_atras >= 0, np.nan)

    caida_abs = close_hace_racha - close
    caida_atr = caida_abs / (atr + EPS)

    sma = close.rolling(sma_len, min_periods=sma_len).mean()
    tendencia_alcista = close > sma

    out = pd.DataFrame(index=df.index)
    out["debilidad"] = debilidad
    out["debil_barra"] = debil_barra.astype(float)
    out["racha"] = racha_int.astype(float)
    out["atr"] = atr
    out["close_hace_racha"] = close_hace_racha
    out["caida_abs"] = caida_abs
    out["caida_atr"] = caida_atr
    out["sma"] = sma
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["racha_min_cfg"] = float(racha_min)
    out["caida_atr_min_cfg"] = float(caida_atr_min)
    out["recupera_frac_cfg"] = float(recupera_frac)

    return out


def generate_signals(df, racha_min, atr_len, caida_atr_min, sma_len, recupera_frac):
    ind = indicators(
        df,
        racha_min=racha_min,
        atr_len=atr_len,
        caida_atr_min=caida_atr_min,
        sma_len=sma_len,
        recupera_frac=recupera_frac,
    )

    close = df["close"]
    n = len(df)

    racha = ind["racha"]
    caida_atr = ind["caida_atr"]
    caida_abs = ind["caida_abs"]
    tendencia_alcista = ind["tendencia_alcista"].astype(bool)
    close_hace_racha = ind["close_hace_racha"]

    cond_entrada = (
        (racha >= racha_min)
        & (caida_atr > caida_atr_min)
        & tendencia_alcista
        & caida_abs.notna()
        & (caida_abs > 0)
    )

    # Desplazamos una barra: la decision se toma con datos ya cerrados
    # (todas las series usadas ya son "hasta la barra actual, cerrada");
    # para evitar look-ahead en la ejecucion, la señal de entrada actua
    # sobre la barra actual (cierre de la barra actual), que es lo pedido
    # en la especificacion de entrada.
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    cond_vals = cond_entrada.values
    caida_abs_vals = caida_abs.values
    close_hace_racha_vals = close_hace_racha.values

    # Necesitamos saber si cada barra es la ultima de la "sesion" (dia).
    # Usamos el cambio de fecha (date) como proxy de fin de sesion regular.
    fechas = pd.Series(df.index).dt.date.values
    es_ultima_de_sesion = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        if fechas[i] != fechas[i + 1]:
            es_ultima_de_sesion[i] = True
    if n > 0:
        es_ultima_de_sesion[n - 1] = True

    in_position = False
    entry_idx = -1
    nivel_salida = np.nan
    barras_en_pos = 0

    for i in range(n):
        if not in_position:
            if cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                barras_en_pos = 0
                objetivo = (1.0 - recupera_frac) * caida_abs_vals[i]
                nivel_salida = close_hace_racha_vals[i] - objetivo
        else:
            barras_en_pos += 1
            salida_por_nivel = close_vals[i] >= nivel_salida
            salida_por_tiempo = barras_en_pos >= HOLD_MAX
            salida_por_sesion = es_ultima_de_sesion[i]

            if salida_por_nivel or salida_por_tiempo or salida_por_sesion:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                nivel_salida = np.nan
                barras_en_pos = 0

    return entries, exits