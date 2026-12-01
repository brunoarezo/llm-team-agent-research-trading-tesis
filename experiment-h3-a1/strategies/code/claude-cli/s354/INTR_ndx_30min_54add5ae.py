import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (3, 12, "int"),
    "umbral_caida": (0.5, 3.0, "float"),
    "ventana_vol": (10, 60, "int"),
    "n_cpr": (2, 10, "int"),
    "cpr_umbral": (0.5, 0.9, "float"),
}


def indicators(df, n_caida, umbral_caida, ventana_vol, n_cpr, cpr_umbral):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    cpr = (close - low) / rng.replace(0.0, np.nan)
    cpr = cpr.fillna(0.5)

    ret = close.pct_change()
    ret_vol = ret.rolling(ventana_vol, min_periods=ventana_vol).std()

    ret_acum = close.pct_change(n_caida)

    cpr_media = cpr.rolling(n_cpr, min_periods=n_cpr).mean()

    umbral_caida_valor = -umbral_caida * ret_vol

    max_prev = high.rolling(n_caida, min_periods=n_caida).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["cpr"] = cpr
    out["ret_acum"] = ret_acum
    out["ret_vol"] = ret_vol
    out["umbral_caida_valor"] = umbral_caida_valor
    out["cpr_media"] = cpr_media
    out["max_prev_n_caida"] = max_prev
    return out


def generate_signals(df, n_caida, umbral_caida, ventana_vol, n_cpr, cpr_umbral):
    ind = indicators(df, n_caida, umbral_caida, ventana_vol, n_cpr, cpr_umbral)

    caida_condicion = ind["ret_acum"] < ind["umbral_caida_valor"]
    absorcion_condicion = ind["cpr_media"] > cpr_umbral

    entries = (caida_condicion & absorcion_condicion).fillna(False)

    close = df["close"]
    high = df["high"]

    hold_max = n_caida * 3

    exits = pd.Series(False, index=df.index)
    in_position = False
    entry_idx = -1
    nivel_salida = np.nan

    high_rolling_max = high.rolling(n_caida, min_periods=n_caida).max().shift(1)

    idx = df.index
    for i in range(len(idx)):
        if not in_position:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
                nivel_salida = high_rolling_max.iloc[i]
        else:
            barras_en_posicion = i - entry_idx
            salida_por_maximo = (
                not np.isnan(nivel_salida) and close.iloc[i] > nivel_salida
            )
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_maximo or salida_por_tiempo:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                nivel_salida = np.nan

    return entries, exits