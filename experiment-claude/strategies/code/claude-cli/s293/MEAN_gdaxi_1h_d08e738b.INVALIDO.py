import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_n": (10, 60, "int"),
    "q_alto": (1.3, 3.0, "float"),
    "q_bajo": (0.3, 1.0, "float"),
    "tercio_umbral": (0.2, 0.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, act_n, q_alto, q_bajo, tercio_umbral, hold_max):
    close = df["close"]
    volume = df["volume"]

    vol_mediana = volume.rolling(act_n, min_periods=act_n).median()
    vol_prev = volume.shift(1)
    vol_prev_mediana = vol_mediana.shift(1)

    ret_2b = close / close.shift(2) - 1.0

    roll_max = df["high"].rolling(act_n, min_periods=act_n).max()
    roll_min = df["low"].rolling(act_n, min_periods=act_n).min()
    roll_range = (roll_max - roll_min).replace(0, np.nan)
    posicion_rango = (close - roll_min) / roll_range

    pico_tics_prev = vol_prev > (q_alto * vol_prev_mediana)
    colapso_tics = volume < (q_bajo * vol_mediana)
    caida_reciente = ret_2b < 0
    vela_bajista = close < close.shift(1)
    zona_baja = posicion_rango <= tercio_umbral

    out = pd.DataFrame(index=df.index)
    out["vol_mediana"] = vol_mediana
    out["vol_prev"] = vol_prev
    out["vol_prev_mediana"] = vol_prev_mediana
    out["ret_2b"] = ret_2b
    out["posicion_rango"] = posicion_rango
    out["pico_tics_prev"] = pico_tics_prev
    out["colapso_tics"] = colapso_tics
    out["caida_reciente"] = caida_reciente
    out["vela_bajista"] = vela_bajista
    out["zona_baja"] = zona_baja
    return out


def generate_signals(df, act_n, q_alto, q_bajo, tercio_umbral, hold_max):
    ind = indicators(df, act_n, q_alto, q_bajo, tercio_umbral, hold_max)

    entries = (
        ind["vela_bajista"]
        & ind["caida_reciente"]
        & ind["pico_tics_prev"]
        & ind["colapso_tics"]
        & ind["zona_baja"]
    ).fillna(False)

    high = df["high"]
    entry_high = high.where(entries).ffill()

    exits = pd.Series(False, index=df.index)
    barras_desde_entrada = pd.Series(np.nan, index=df.index)

    contador = np.nan
    ultimo_entry_idx = None
    for i in range(len(df)):
        if entries.iloc[i]:
            contador = 0
            ultimo_entry_idx = i
        elif ultimo_entry_idx is not None:
            contador += 1
        barras_desde_entrada.iloc[i] = contador

    supera_maximo_entrada = high > entry_high
    limite_tiempo = barras_desde_entrada >= hold_max

    exits = (supera_maximo_entrada | limite_tiempo).fillna(False)
    exits = exits & barras_desde_entrada.notna()

    return entries, exits