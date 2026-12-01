import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ancla_larga": (80, 250, "int"),
    "ancla_corta": (10, 40, "int"),
    "retro_atr": (0.5, 3.0, "float"),
    "atr_periodo": (7, 28, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ancla_larga, ancla_corta, retro_atr, atr_periodo, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_larga = close.rolling(ancla_larga, min_periods=ancla_larga).mean()
    sma_corta = close.rolling(ancla_corta, min_periods=ancla_corta).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    max_reciente = high.rolling(ancla_corta, min_periods=ancla_corta).max().shift(1)
    retroceso = max_reciente - close

    tendencia_alcista = close > sma_larga
    retroceso_en_curso = close < sma_corta
    retroceso_significativo = retroceso > (retro_atr * atr)
    vela_alcista = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_corta"] = sma_corta
    out["atr"] = atr
    out["max_reciente"] = max_reciente
    out["retroceso"] = retroceso
    out["retroceso_umbral"] = retro_atr * atr
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["retroceso_en_curso"] = retroceso_en_curso.astype(float)
    out["retroceso_significativo"] = retroceso_significativo.astype(float)
    out["vela_alcista"] = vela_alcista.astype(float)
    return out


def generate_signals(df, ancla_larga, ancla_corta, retro_atr, atr_periodo, hold_max):
    ind = indicators(df, ancla_larga, ancla_corta, retro_atr, atr_periodo, hold_max)
    close = df["close"]

    tendencia_alcista = ind["tendencia_alcista"] > 0
    retroceso_en_curso = ind["retroceso_en_curso"] > 0
    retroceso_significativo = ind["retroceso_significativo"] > 0
    vela_alcista = ind["vela_alcista"] > 0

    validos = (
        ind["sma_larga"].notna()
        & ind["sma_corta"].notna()
        & ind["atr"].notna()
        & ind["max_reciente"].notna()
    )

    entries = (
        tendencia_alcista
        & retroceso_en_curso
        & retroceso_significativo
        & vela_alcista
        & validos
    ).fillna(False)

    cruce_salida = close > ind["sma_corta"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    cruce_arr = cruce_salida.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida_por_cruce = bool(cruce_arr[i])
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_cruce or salida_por_tiempo:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits