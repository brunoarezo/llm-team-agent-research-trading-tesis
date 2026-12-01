import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (20, 120, "int"),
    "umbral_pos": (0.75, 0.95, "float"),
    "momentum_n": (3, 20, "int"),
    "salida_pos": (0.35, 0.65, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, rango_n, umbral_pos, momentum_n, salida_pos, hold_max):
    high_roll = df["high"].rolling(window=rango_n, min_periods=rango_n).max()
    low_roll = df["low"].rolling(window=rango_n, min_periods=rango_n).min()

    rango = high_roll - low_roll
    rango_seguro = rango.replace(0, np.nan)

    pos = (df["close"] - low_roll) / rango_seguro
    pos = pos.clip(lower=0.0, upper=1.0)

    close_pasado = df["close"].shift(momentum_n)
    momentum_ok = (df["close"] > close_pasado).astype(float)

    out = pd.DataFrame(index=df.index)
    out["high_roll"] = high_roll
    out["low_roll"] = low_roll
    out["rango"] = rango
    out["pos"] = pos
    out["close_pasado"] = close_pasado
    out["momentum_ok"] = momentum_ok
    out["umbral_pos"] = umbral_pos
    out["salida_pos"] = salida_pos

    return out


def generate_signals(df, rango_n, umbral_pos, momentum_n, salida_pos, hold_max):
    ind = indicators(df, rango_n, umbral_pos, momentum_n, salida_pos, hold_max)

    pos = ind["pos"]
    momentum_ok = ind["momentum_ok"] > 0.5

    valid = pos.notna() & ind["close_pasado"].notna()

    entradas = valid & (pos > umbral_pos) & momentum_ok
    entradas = entradas.fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    pos_vals = pos.values
    entradas_vals = entradas.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            valor_pos = pos_vals[i]
            condicion_salida_pos = (not np.isnan(valor_pos)) and (valor_pos < salida_pos)
            condicion_hold = barras_en_posicion >= hold_max

            if condicion_salida_pos or condicion_hold:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
            continue

        if entradas_vals[i]:
            en_posicion = True
            barras_en_posicion = 0

    return entradas, salidas