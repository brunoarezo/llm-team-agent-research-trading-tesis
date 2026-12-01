import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (10, 60, "int"),
    "comp_pct": (5.0, 40.0, "float"),
    "salida_n": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
    "lookback_ref": (100, 500, "int"),
}


def indicators(df, canal_n, comp_pct, salida_n, hold_max, lookback_ref):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_n_i = int(canal_n)
    salida_n_i = int(salida_n)
    lookback_ref_i = int(lookback_ref)

    rolling_high = high.rolling(canal_n_i, min_periods=canal_n_i).max()
    rolling_low = low.rolling(canal_n_i, min_periods=canal_n_i).min()

    canal_rango_norm = (rolling_high - rolling_low) / close

    # Percentil histórico del rango normalizado, calculado solo con datos pasados
    # (min_periods evita usar ventanas incompletas al inicio de la serie).
    percentil_umbral = canal_rango_norm.rolling(
        lookback_ref_i, min_periods=lookback_ref_i
    ).quantile(comp_pct / 100.0)

    comprimido = canal_rango_norm < percentil_umbral

    # Niveles de ruptura: máximo/mínimo de las canal_n barras PREVIAS (excluye la barra actual)
    ruptura_alza_nivel = rolling_high.shift(1)
    salida_nivel = low.rolling(salida_n_i, min_periods=salida_n_i).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["canal_rango_norm"] = canal_rango_norm
    out["percentil_umbral"] = percentil_umbral
    out["comprimido"] = comprimido
    out["ruptura_alza_nivel"] = ruptura_alza_nivel
    out["salida_nivel"] = salida_nivel
    return out


def generate_signals(df, canal_n, comp_pct, salida_n, hold_max, lookback_ref):
    ind = indicators(df, canal_n, comp_pct, salida_n, hold_max, lookback_ref)
    close = df["close"]

    comprimido_prev = ind["comprimido"].shift(1).fillna(False).astype(bool)
    ruptura_alza_nivel = ind["ruptura_alza_nivel"]
    salida_nivel = ind["salida_nivel"]

    entries = comprimido_prev & (close > ruptura_alza_nivel)
    entries = entries.fillna(False)

    salida_trailing = (close < salida_nivel).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    hold_max_i = int(hold_max)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    salida_arr = salida_trailing.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = salida_arr[i] or (barras_en_posicion >= hold_max_i)
            if salir:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                # si además hay una entrada nueva en la misma barra de salida,
                # se ignora para no reabrir instantáneamente
                continue
        if (not en_posicion) and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits