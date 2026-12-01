import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mom": (180, 540, "int"),
    "n_pers": (15, 60, "int"),
    "umbral_pers": (0.45, 0.70, "float"),
    "n_corta": (10, 40, "int"),
    "hold_max": (60, 240, "int"),
}


def indicators(df, n_mom, n_pers, umbral_pers, n_corta, hold_max):
    close = df["close"]

    retorno_12s = close / close.shift(n_mom) - 1

    alza = (close > close.shift(1)).astype(float)
    frac_alza = alza.rolling(n_pers).mean()

    sma_corta = close.rolling(n_corta).mean()

    out = pd.DataFrame(index=df.index)
    out["retorno_12s"] = retorno_12s
    out["frac_alza"] = frac_alza
    out["sma_corta"] = sma_corta
    out["umbral_pers"] = umbral_pers
    return out


def generate_signals(df, n_mom, n_pers, umbral_pers, n_corta, hold_max):
    close = df["close"]

    retorno_12s = close / close.shift(n_mom) - 1
    alza = (close > close.shift(1)).astype(float)
    frac_alza = alza.rolling(n_pers).mean()
    sma_corta = close.rolling(n_corta).mean()

    cond_mom = retorno_12s > 0
    cond_pers = frac_alza >= umbral_pers
    cond_tendencia = close > sma_corta

    entries_raw = cond_mom & cond_pers & cond_tendencia
    entries_raw = entries_raw.fillna(False)

    debajo_sma = (close < sma_corta).fillna(False)
    debajo_sma_2 = debajo_sma & debajo_sma.shift(1).fillna(False)

    mom_negativo = (retorno_12s < 0).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_vals = entries_raw.values
    debajo_sma_2_vals = debajo_sma_2.values
    mom_neg_vals = mom_negativo.values

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_vals[i]:
                entries_out[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = debajo_sma_2_vals[i] or mom_neg_vals[i] or (barras_en_posicion >= hold_max)
            if salir:
                exits_out[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits