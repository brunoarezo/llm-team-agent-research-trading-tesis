import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (10, 30, "int"),
    "k_rango": (1.5, 3.0, "float"),
    "pos_cierre": (0.2, 0.5, "float"),
    "objetivo_atr": (0.4, 1.5, "float"),
    "hold_max": (6, 24, "int"),
}


def indicators(df, atr_periodo, k_rango, pos_cierre, objetivo_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    atr = rango.rolling(atr_periodo).mean()

    rango_norm = rango / atr
    pos_en_rango = (close - low) / rango.replace(0, np.nan)
    vela_bajista = (close < open_).astype(float)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr"] = atr
    out["rango_norm"] = rango_norm
    out["pos_en_rango"] = pos_en_rango
    out["vela_bajista"] = vela_bajista
    out["close"] = close
    out["low"] = low
    out["open"] = open_
    return out


def generate_signals(df, atr_periodo, k_rango, pos_cierre, objetivo_atr, hold_max):
    ind = indicators(df, atr_periodo, k_rango, pos_cierre, objetivo_atr, hold_max)

    n = len(df)
    close = df["close"]
    low = df["low"]

    rango = ind["rango"]
    atr = ind["atr"]
    pos_en_rango = ind["pos_en_rango"]
    vela_bajista = ind["vela_bajista"]

    cond_rango = rango > (k_rango * atr)
    cond_bajista = vela_bajista > 0.5
    cond_cierre_alto = pos_en_rango > pos_cierre

    senal_barra = (cond_rango & cond_bajista & cond_cierre_alto).fillna(False)

    # La entrada ocurre en la barra siguiente al cierre de la señal.
    entrada_disparo = senal_barra.shift(1).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada_idx = -1
    close_entrada = np.nan
    low_senal = np.nan
    atr_entrada = np.nan

    close_vals = close.values
    low_vals = low.values
    entrada_disparo_vals = entrada_disparo.values
    atr_vals = atr.values

    for i in range(n):
        if not en_posicion:
            if entrada_disparo_vals[i]:
                # La barra de señal es la anterior (i-1)
                en_posicion = True
                barra_entrada_idx = i
                close_entrada = close_vals[i]
                low_senal = low_vals[i - 1] if i - 1 >= 0 else np.nan
                atr_entrada = atr_vals[i - 1] if i - 1 >= 0 else np.nan
                entries.iloc[i] = True
        else:
            objetivo = close_entrada + objetivo_atr * atr_entrada
            barras_transcurridas = i - barra_entrada_idx

            salida = False
            if not np.isnan(objetivo) and close_vals[i] > objetivo:
                salida = True
            elif barras_transcurridas >= hold_max:
                salida = True
            elif not np.isnan(low_senal) and close_vals[i] < low_senal:
                salida = True

            if salida:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada_idx = -1
                close_entrada = np.nan
                low_senal = np.nan
                atr_entrada = np.nan

    return entries, exits