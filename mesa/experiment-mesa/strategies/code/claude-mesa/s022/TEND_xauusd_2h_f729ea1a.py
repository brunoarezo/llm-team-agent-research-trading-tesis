import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (16, 28, "int"),
    "m": (44, 68, "int"),
}

COLCHON = 0.5
ATR_WINDOW = 60


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, k, m):
    close = df["close"]

    tr = _true_range(df)
    atr60 = tr.rolling(ATR_WINDOW).mean().shift(1)

    techo_k = close.shift(1).rolling(k).max()

    nivel_superior = techo_k + COLCHON * atr60

    hour = pd.Series(df.index.hour, index=df.index)
    hora_operable = (hour % 2 == 0) & (hour != 0)

    out = pd.DataFrame(index=df.index)
    out["techo_k"] = techo_k
    out["atr60"] = atr60
    out["nivel_superior"] = nivel_superior
    out["hora_operable"] = hora_operable
    out["close"] = close
    return out


def generate_signals(df, k, m):
    ind = indicators(df, k, m)
    close = ind["close"]
    nivel_superior = ind["nivel_superior"]
    atr60 = ind["atr60"]
    hora_operable = ind["hora_operable"]

    n = len(df)
    valid = nivel_superior.notna() & atr60.notna()

    cond_nivel = valid & (close > nivel_superior)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hold_bars = min(44, max(20, round(1.5 * k)))

    en_posicion = False
    barras_en_posicion = 0
    nivel_e = np.nan
    desde_ultima_admisible = None  # barras desde última barra que cumplió cond_nivel (para dormancia)

    close_arr = close.values
    atr_arr = atr60.values
    cond_nivel_arr = cond_nivel.values
    hora_op_arr = hora_operable.values
    nivel_sup_arr = nivel_superior.values

    salida_pendiente = False

    for i in range(n):
        hora_ok = bool(hora_op_arr[i])

        if en_posicion:
            barras_en_posicion += 1

        # actualizar contador de dormancia: cuenta barras desde la última señal admisible
        if desde_ultima_admisible is not None:
            desde_ultima_admisible += 1

        # Lógica de salida (solo si hay posición abierta)
        if en_posicion:
            cond_a = (not math.isnan(atr_arr[i])) and (close_arr[i] < nivel_e - COLCHON * atr_arr[i])
            cond_b = barras_en_posicion >= hold_bars
            condicion_salida = cond_a or cond_b

            if condicion_salida or salida_pendiente:
                if hora_ok:
                    exits[i] = True
                    en_posicion = False
                    barras_en_posicion = 0
                    nivel_e = np.nan
                    salida_pendiente = False
                else:
                    salida_pendiente = True

        # Lógica de entrada (solo si no hay posición abierta, tras procesar posible salida)
        if not en_posicion and not salida_pendiente:
            if hora_ok and cond_nivel_arr[i]:
                dormancia_ok = (desde_ultima_admisible is None) or (desde_ultima_admisible > m)
                if dormancia_ok:
                    entries[i] = True
                    en_posicion = True
                    barras_en_posicion = 0
                    nivel_e = nivel_sup_arr[i] - COLCHON * atr_arr[i] if False else None
                    # nivel_e debe ser techo_k congelado, no nivel_superior
                    nivel_e = ind["techo_k"].values[i]

        # actualizar contador de dormancia si esta barra cumplió cond_nivel (señal cruda admisible)
        if cond_nivel_arr[i]:
            desde_ultima_admisible = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits