import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_barras": (4, 24, "int"),
    "umbral_caida": (0.02, 0.10, "float"),
    "n_vol": (10, 60, "int"),
    "pico_tics": (2.0, 6.0, "float"),
    "calma_tics": (0.4, 1.2, "float"),
}


def indicators(df, k_barras, umbral_caida, n_vol, pico_tics, calma_tics):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    caida = (close - close.shift(k_barras)) / close.shift(k_barras)

    vol_mediana = volume.rolling(n_vol, min_periods=n_vol).median()
    act = volume / vol_mediana

    cascada_barra = (caida <= -umbral_caida) & (act >= pico_tics)
    hubo_cascada_reciente = cascada_barra.rolling(k_barras, min_periods=1).max().astype(bool)

    calma_actual = act <= calma_tics
    vela_alcista = close >= open_

    sma_vol_norm = close.rolling(n_vol, min_periods=n_vol).mean()

    out = pd.DataFrame(index=df.index)
    out["caida"] = caida
    out["act"] = act
    out["hubo_cascada_reciente"] = hubo_cascada_reciente.astype(float)
    out["calma_actual"] = calma_actual.astype(float)
    out["vela_alcista"] = vela_alcista.astype(float)
    out["sma_vol_norm"] = sma_vol_norm
    return out


def generate_signals(df, k_barras, umbral_caida, n_vol, pico_tics, calma_tics):
    ind = indicators(df, k_barras, umbral_caida, n_vol, pico_tics, calma_tics)
    close = df["close"]

    hubo_cascada_reciente = ind["hubo_cascada_reciente"].astype(bool)
    calma_actual = ind["calma_actual"].astype(bool)
    vela_alcista = ind["vela_alcista"].astype(bool)
    sma_vol_norm = ind["sma_vol_norm"]

    condicion_entrada = hubo_cascada_reciente & calma_actual & vela_alcista

    entries = condicion_entrada.shift(1).fillna(False).astype(bool)

    condicion_salida = close >= sma_vol_norm
    exits = condicion_salida.shift(1).fillna(False).astype(bool)

    hold_max = k_barras * 3
    entry_idx = pd.Series(np.where(entries, np.arange(len(df)), np.nan), index=df.index)
    entry_idx_ffill = entry_idx.where(entries).ffill()
    barras_desde_entrada = pd.Series(np.arange(len(df)), index=df.index) - entry_idx_ffill
    salida_por_tiempo = barras_desde_entrada >= hold_max
    salida_por_tiempo = salida_por_tiempo.fillna(False)

    exits = (exits | salida_por_tiempo).astype(bool)

    return entries, exits