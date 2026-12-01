import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 40, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "pos_cierre": (0.15, 0.45, "float"),
    "n_ma": (10, 40, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_rango, k_rango, pos_cierre, n_ma, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango_pct = (high - low) / close
    rango_medio = rango_pct.rolling(n_rango).mean()
    rango_ratio = rango_pct / rango_medio

    rango_barra = (high - low).replace(0, np.nan)
    pos_close_en_rango = (close - low) / rango_barra

    ma = close.rolling(n_ma).mean()
    dist_ma = (close - ma) / ma

    out = pd.DataFrame(index=df.index)
    out["rango_pct"] = rango_pct
    out["rango_medio"] = rango_medio
    out["rango_ratio"] = rango_ratio
    out["pos_close_en_rango"] = pos_close_en_rango
    out["ma"] = ma
    out["dist_ma"] = dist_ma
    return out


def generate_signals(df, n_rango, k_rango, pos_cierre, n_ma, hold_max):
    ind = indicators(df, n_rango, k_rango, pos_cierre, n_ma, hold_max)

    cond_rango = ind["rango_ratio"] > k_rango
    cond_pos = ind["pos_close_en_rango"] < pos_cierre
    cond_bajo_ma = df["close"] < ind["ma"]

    valido = ind["rango_medio"].notna() & ind["ma"].notna() & ind["pos_close_en_rango"].notna()

    entries = cond_rango & cond_pos & cond_bajo_ma & valido
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    ma = ind["ma"]

    en_posicion = False
    barras_en_pos = 0

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            recupero_ma = pd.notna(ma.iloc[i]) and close.iloc[i] >= ma.iloc[i]
            if recupero_ma or barras_en_pos >= hold_max:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
            continue

        if entries.iloc[i]:
            en_posicion = True
            barras_en_pos = 0

    return entries, exits