import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (15, 60, "int"),
    "pct_entrada": (0.05, 0.35, "float"),
    "pct_salida": (0.35, 0.65, "float"),
    "M": (5, 30, "int"),
    "atr_mult": (0.8, 2.0, "float"),
}


def indicators(df, N, pct_entrada, pct_salida, M, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_max = high.rolling(window=N, min_periods=N).max()
    roll_min = low.rolling(window=N, min_periods=N).min()
    rango = roll_max - roll_min
    rango_seguro = rango.replace(0, np.nan)
    pos_en_rango = (close - roll_min) / rango_seguro

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_medio = true_range.rolling(window=20, min_periods=20).mean()

    min_estructural = low.rolling(window=250, min_periods=250).min()

    out = pd.DataFrame(index=df.index)
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["rango"] = rango
    out["pos_en_rango"] = pos_en_rango
    out["true_range"] = true_range
    out["atr_medio"] = atr_medio
    out["min_estructural"] = min_estructural
    return out


def generate_signals(df, N, pct_entrada, pct_salida, M, atr_mult):
    ind = indicators(df, N, pct_entrada, pct_salida, M, atr_mult)
    close = df["close"]

    cond_decil = ind["pos_en_rango"] < pct_entrada
    cond_no_ruptura = close > ind["min_estructural"]
    cond_presion = ind["true_range"] > (atr_mult * ind["atr_medio"])

    entradas_crudas = (cond_decil & cond_no_ruptura & cond_presion).fillna(False).to_numpy()
    salida_mediana = (ind["pos_en_rango"] > pct_salida).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if entradas_crudas[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_mediana[i] or barras_en_posicion >= M:
                exits[i] = True
                en_posicion = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits