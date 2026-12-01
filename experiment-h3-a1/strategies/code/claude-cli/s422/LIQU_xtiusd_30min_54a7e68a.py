import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_atr": (10, 60, "int"),
    "barras_caida": (2, 8, "int"),
    "umbral_caida": (1.0, 4.0, "float"),
    "mult_actividad": (1.2, 4.0, "float"),
    "barras_hold": (3, 20, "int"),
}


def indicators(df, ventana_atr, barras_caida, umbral_caida, mult_actividad, barras_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    vol_med = volume.rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    caida_acum = close - close.shift(barras_caida)

    rango_rel = tr / atr
    actividad_rel = volume / vol_med

    denom = tr.replace(0, np.nan)
    posicion_cierre = (close - low) / denom

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["vol_med"] = vol_med
    out["caida_acum"] = caida_acum
    out["caida_umbral"] = -umbral_caida * atr
    out["rango_rel"] = rango_rel
    out["actividad_rel"] = actividad_rel
    out["posicion_cierre"] = posicion_cierre

    return out


def generate_signals(df, ventana_atr, barras_caida, umbral_caida, mult_actividad, barras_hold):
    ind = indicators(
        df,
        ventana_atr=ventana_atr,
        barras_caida=barras_caida,
        umbral_caida=umbral_caida,
        mult_actividad=mult_actividad,
        barras_hold=barras_hold,
    )

    cond_caida = ind["caida_acum"] < ind["caida_umbral"]
    cond_rango = ind["rango_rel"] > 1.0
    cond_actividad = ind["actividad_rel"] > mult_actividad
    cond_rechazo = ind["posicion_cierre"] > 0.6

    senal_entrada = cond_caida & cond_rango & cond_actividad & cond_rechazo
    senal_entrada = senal_entrada.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    senal = senal_entrada.to_numpy()

    en_posicion = False
    barra_entrada = -1
    max_entrada = np.nan
    min_entrada = np.nan
    atr_entrada = np.nan

    for i in range(n):
        if en_posicion:
            objetivo_arriba = max_entrada + 0.5 * atr_entrada
            objetivo_abajo = min_entrada - 1.0 * atr_entrada

            salir = False
            if close[i] > objetivo_arriba:
                salir = True
            elif (i - barra_entrada) >= barras_hold:
                salir = True
            elif close[i] < objetivo_abajo:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
            continue

        if senal[i] and not np.isnan(atr[i]):
            entries.iloc[i] = True
            en_posicion = True
            barra_entrada = i
            max_entrada = high[i]
            min_entrada = low[i]
            atr_entrada = atr[i]

    return entries, exits