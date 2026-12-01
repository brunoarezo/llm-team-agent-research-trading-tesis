import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Concesión de liquidez del hueco de baja actividad (XAUUSD, 1H)
#
# Tesis: en una barra de baja actividad (pocos tics = libro fino) un
# desplazamiento bajista brusco (grande respecto al ATR) es la firma de una
# ejecución forzada que no encuentra contraparte al precio justo, no de
# información nueva. Cuando la actividad vuelve a superar su propio nivel
# reciente, la concesión pagada se revierte. Todo se mide de forma relativa
# y autoescalada (ATR y mediana móvil de volumen de tics): no hay ninguna
# hora ni calendario fijo en la regla.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),        # periodo del ATR usado para escalar el movimiento de la barra
    "caida_atr": (0.3, 2.5, "float"),  # caída mínima de la barra, en múltiplos de ATR
    "act_n": (10, 60, "int"),       # ventana para la mediana móvil de volumen de tics
    "act_k": (0.3, 1.0, "float"),   # fracción de la mediana de volumen que define "libro fino"
    "hold_max": (2, 24, "int"),     # tope de barras en la operación si la liquidez no vuelve antes
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, atr_n, caida_atr, act_n, act_k, hold_max):
    atr_n = int(atr_n)
    act_n = int(act_n)
    hold_max = int(hold_max)

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Movimiento de la barra en unidades de precio (negativo = bajista)
    bar_move = df["close"] - df["open"]

    # Movimiento normalizado por ATR: negativo y grande en magnitud = caída brusca
    move_atr = bar_move / atr.replace(0, np.nan)

    # Actividad relativa: volumen de tics de la barra frente a su propia mediana reciente
    vol_median = df["volume"].rolling(act_n, min_periods=act_n).median()
    vol_ratio = df["volume"] / vol_median.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["bar_move"] = bar_move
    out["move_atr"] = move_atr
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["caida_atr_threshold"] = -caida_atr
    out["act_k_threshold"] = act_k
    out["hold_max"] = hold_max
    return out


def generate_signals(df, atr_n, caida_atr, act_n, act_k, hold_max):
    atr_n = int(atr_n)
    act_n = int(act_n)
    hold_max = int(hold_max)

    ind = indicators(df, atr_n, caida_atr, act_n, act_k, hold_max)

    # Condición de entrada: caída brusca (en múltiplos de ATR) sobre una barra
    # de baja actividad (volumen de tics por debajo de act_k veces su mediana).
    cond_caida = ind["move_atr"] < -caida_atr
    cond_libro_fino = ind["vol_ratio"] < act_k
    raw_entry = (cond_caida & cond_libro_fino).fillna(False).to_numpy()

    # Condición de "liquidez ha vuelto": volumen de tics actual por encima de
    # la mediana móvil reciente (calculada de forma causal, sin datos futuros).
    liquidity_back = (df["volume"] > ind["vol_median"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
            continue

        # ya en posición: contamos barras transcurridas desde la entrada
        bars_held += 1
        if liquidity_back[i] or bars_held >= hold_max:
            exits[i] = True
            in_position = False
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits