import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (40, 150, "int"),
    "filtro_n": (30, 250, "int"),
    "salida_n": (10, 60, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, canal_n, filtro_n, salida_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de Donchian de entrada: máximo de los 'canal_n' cierres previos
    # (excluye la barra actual mediante shift(1))
    canal_max = close.shift(1).rolling(window=canal_n, min_periods=canal_n).max()

    # Media móvil de filtro de tendencia
    sma_filtro = close.rolling(window=filtro_n, min_periods=filtro_n).mean()

    # Canal opuesto de salida: mínimo de los 'salida_n' cierres previos
    canal_min_salida = close.shift(1).rolling(window=salida_n, min_periods=salida_n).min()

    # ATR(14) clásico (Wilder), calculado solo con datos pasados/actuales
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max_entrada"] = canal_max
    out["sma_filtro"] = sma_filtro
    out["canal_min_salida"] = canal_min_salida
    out["atr14"] = atr14
    out["stop_nivel"] = close - atr_mult * atr14
    return out


def generate_signals(df, canal_n, filtro_n, salida_n, atr_mult):
    close = df["close"]
    ind = indicators(df, canal_n, filtro_n, salida_n, atr_mult)

    canal_max = ind["canal_max_entrada"]
    sma_filtro = ind["sma_filtro"]
    canal_min_salida = ind["canal_min_salida"]
    atr14 = ind["atr14"]

    valid = canal_max.notna() & sma_filtro.notna()

    # Entrada: ruptura del canal de Donchian en el sentido de la tendencia mayor
    entries = (close > canal_max) & (close > sma_filtro) & valid
    entries = entries.fillna(False)

    # Nivel de stop fijado en la barra de entrada: entrada_precio - atr_mult * ATR(14)
    # Se propaga hacia adelante desde cada barra de entrada hasta la siguiente,
    # usando únicamente información disponible en el momento de entrar.
    stop_en_entrada = (close - atr_mult * atr14).where(entries)
    stop_vigente = stop_en_entrada.ffill()

    salida_canal = canal_min_salida.notna() & (close < canal_min_salida)
    salida_stop = stop_vigente.notna() & (close < stop_vigente)

    exits = (salida_canal | salida_stop).fillna(False)

    return entries, exits