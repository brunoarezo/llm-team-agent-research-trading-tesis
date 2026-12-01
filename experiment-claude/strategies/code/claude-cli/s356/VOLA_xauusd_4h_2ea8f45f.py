import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent": (30, 150, "int"),
    "pct_rango": (0.80, 0.97, "float"),
    "vent_tend": (10, 60, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, vent, pct_rango, vent_tend, hold_max):
    rango_rel = (df["high"] - df["low"]) / df["close"]

    pct_rango_roll = rango_rel.rolling(vent, min_periods=vent).quantile(pct_rango)
    mediana_roll = rango_rel.rolling(vent, min_periods=vent).median()

    rango_rel_prev = rango_rel.shift(1)
    pct_rango_roll_prev = pct_rango_roll.shift(1)
    mediana_roll_prev = mediana_roll.shift(1)

    sma_tend = df["close"].rolling(vent_tend, min_periods=vent_tend).mean()

    expansion_previa = (rango_rel_prev > pct_rango_roll_prev).astype(float)
    normalizacion_actual = (rango_rel < mediana_roll_prev).astype(float)
    tendencia_intacta = (df["close"] > sma_tend).astype(float)

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["rango_rel_prev"] = rango_rel_prev
    out["pct_rango_roll_prev"] = pct_rango_roll_prev
    out["mediana_roll_prev"] = mediana_roll_prev
    out["sma_tend"] = sma_tend
    out["expansion_previa"] = expansion_previa
    out["normalizacion_actual"] = normalizacion_actual
    out["tendencia_intacta"] = tendencia_intacta
    return out


def generate_signals(df, vent, pct_rango, vent_tend, hold_max):
    ind = indicators(df, vent, pct_rango, vent_tend, hold_max)

    condicion_entrada = (
        (ind["expansion_previa"] > 0)
        & (ind["normalizacion_actual"] > 0)
        & (ind["tendencia_intacta"] > 0)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    cond = condicion_entrada.to_numpy()

    en_posicion = False
    barra_entrada = -1
    max_entrada = np.nan
    min_expansion = np.nan

    for i in range(n):
        if not en_posicion:
            if cond[i]:
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada = i
                max_entrada = high[i]
                min_expansion = low[i - 1] if i - 1 >= 0 else -np.inf
        else:
            barras_transcurridas = i - barra_entrada
            salida_objetivo = close[i] > max_entrada
            salida_stop = close[i] < min_expansion
            salida_tiempo = barras_transcurridas >= hold_max

            if salida_objetivo or salida_stop or salida_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                max_entrada = np.nan
                min_expansion = np.nan

    return entries, exits