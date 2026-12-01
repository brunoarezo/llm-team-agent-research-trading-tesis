import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_window": (10, 60, "int"),
    "rango_mult": (1.2, 3.5, "float"),
    "vol_mult": (1.2, 3.5, "float"),
    "stop_mult": (0.2, 2.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_window, rango_mult, vol_mult, stop_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = (high - low).astype(float)
    rango_sma = rango.rolling(window=atr_window, min_periods=atr_window).mean()
    vol_sma = volume.rolling(window=atr_window, min_periods=atr_window).mean()

    close_pos = (close - low) / rango.replace(0.0, np.nan)
    rango_umbral = rango_sma * rango_mult
    vol_umbral = vol_sma * vol_mult
    punto_medio = low + 0.5 * rango

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_sma"] = rango_sma
    out["vol_sma"] = vol_sma
    out["close_pos"] = close_pos
    out["rango_umbral"] = rango_umbral
    out["vol_umbral"] = vol_umbral
    out["punto_medio"] = punto_medio
    return out


def generate_signals(df, atr_window, rango_mult, vol_mult, stop_mult, hold_max):
    ind = indicators(df, atr_window, rango_mult, vol_mult, stop_mult, hold_max)

    close = df["close"]
    low = df["low"]
    volume = df["volume"]
    n = len(df)

    cond_rango = ind["rango"] > ind["rango_umbral"]
    cond_cierre_bajo = ind["close_pos"] < 0.25
    cond_vol = volume > ind["vol_umbral"]

    señal_barra = (cond_rango & cond_cierre_bajo & cond_vol).fillna(False)

    # Entrada se materializa en la barra SIGUIENTE a la señal (sin shift(-n)).
    entradas = señal_barra.shift(1).fillna(False)
    entradas = entradas.to_numpy(copy=True)

    rango_vals = ind["rango"].to_numpy(copy=True)
    low_vals = low.to_numpy(copy=True)
    close_vals = close.to_numpy(copy=True)
    punto_medio_vals = ind["punto_medio"].to_numpy(copy=True)

    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    barra_entrada = -1
    low_entrada = np.nan
    rango_entrada = np.nan
    punto_medio_entrada = np.nan

    for i in range(n):
        if not en_posicion:
            if entradas[i]:
                en_posicion = True
                barra_entrada = i
                low_entrada = low_vals[barra_entrada - 1] if barra_entrada > 0 else low_vals[i]
                rango_entrada = rango_vals[barra_entrada - 1] if barra_entrada > 0 else rango_vals[i]
                punto_medio_entrada = (
                    punto_medio_vals[barra_entrada - 1]
                    if barra_entrada > 0
                    else punto_medio_vals[i]
                )
        else:
            barras_en_posicion = i - barra_entrada
            stop_nivel = low_entrada - stop_mult * rango_entrada

            toma_ganancia = close_vals[i] > punto_medio_entrada
            stop_perdida = close_vals[i] < stop_nivel
            tope_tiempo = barras_en_posicion >= hold_max

            if toma_ganancia or stop_perdida or tope_tiempo:
                salidas[i] = True
                en_posicion = False
                barra_entrada = -1

    entradas_series = pd.Series(entradas, index=df.index)
    salidas_series = pd.Series(salidas, index=df.index)
    return entradas_series, salidas_series