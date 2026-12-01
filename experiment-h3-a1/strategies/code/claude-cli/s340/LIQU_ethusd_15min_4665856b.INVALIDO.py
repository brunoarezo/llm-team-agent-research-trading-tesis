import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mult_mecha": (1.5, 4.0, "float"),
    "n_atr": (10, 60, "int"),
    "hora_inicio_us": (12, 16, "int"),
    "hora_fin_us": (19, 23, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, mult_mecha, n_atr, hora_inicio_us, hora_fin_us, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = (high - low)
    rango_medio = rango.rolling(window=n_atr, min_periods=n_atr).mean()

    cuerpo_min = pd.concat([open_, close], axis=1).min(axis=1)
    mecha_inferior = cuerpo_min - low

    rango_barra = (high - low).replace(0, np.nan)
    punto_medio = low + rango_barra / 2.0

    hora_utc = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["rango_medio"] = rango_medio
    out["mecha_inferior"] = mecha_inferior
    out["mecha_ratio"] = mecha_inferior / rango_medio
    out["punto_medio"] = punto_medio
    out["cierre_sobre_medio"] = close - punto_medio
    out["hora_utc"] = hora_utc
    return out


def generate_signals(df, mult_mecha, n_atr, hora_inicio_us, hora_fin_us, hold_bars):
    ind = indicators(df, mult_mecha, n_atr, hora_inicio_us, hora_fin_us, hold_bars)

    mecha_grande = ind["mecha_inferior"] > (mult_mecha * ind["rango_medio"])
    recupera = ind["cierre_sobre_medio"] > 0

    fuera_us = (ind["hora_utc"] < hora_inicio_us) | (ind["hora_utc"] >= hora_fin_us)

    condicion_valida = ind["rango_medio"].notna() & (df["high"] > df["low"])

    entradas = mecha_grande & recupera & fuera_us & condicion_valida
    entradas = entradas.fillna(False)

    n = len(df)
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    entradas_arr = entradas.to_numpy()

    salidas_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    idx_entrada = -1
    high_entrada = np.nan
    low_entrada = np.nan

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - idx_entrada
            if barras_transcurridas >= 1:
                salir = False
                if high[i] > high_entrada:
                    salir = True
                elif low[i] < low_entrada:
                    salir = True
                elif barras_transcurridas >= hold_bars:
                    salir = True

                if salir:
                    salidas_arr[i] = True
                    en_posicion = False
                    idx_entrada = -1

        if (not en_posicion) and entradas_arr[i]:
            en_posicion = True
            idx_entrada = i
            high_entrada = high[i]
            low_entrada = low[i]
            entradas_arr[i] = True
        elif en_posicion and entradas_arr[i] and idx_entrada != i:
            entradas_arr[i] = False

    if en_posicion and n > 0:
        salidas_arr[n - 1] = True

    entradas_final = pd.Series(entradas_arr, index=df.index)
    salidas_final = pd.Series(salidas_arr, index=df.index)

    return entradas_final, salidas_final