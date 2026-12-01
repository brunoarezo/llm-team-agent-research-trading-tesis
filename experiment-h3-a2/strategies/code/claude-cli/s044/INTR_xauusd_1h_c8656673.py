import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_ancla": (9, 16, "int"),
    "k_ventana": (2, 8, "int"),
    "umbral_atr": (0.3, 2.5, "float"),
    "atr_periodo": (7, 30, "int"),
    "hold_bars": (2, 10, "int"),
}


def _atr(df, atr_periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_periodo, min_periods=atr_periodo).mean()


def indicators(df, hora_ancla, k_ventana, umbral_atr, atr_periodo, hold_bars):
    close = df["close"]

    atr = _atr(df, atr_periodo)
    ret_ventana = close / close.shift(k_ventana) - 1.0
    umbral_normalizado = umbral_atr * (atr / close)
    es_barra_ancla = df.index.hour == hora_ancla

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_ventana"] = ret_ventana
    out["umbral_normalizado"] = umbral_normalizado
    out["es_barra_ancla"] = es_barra_ancla.astype(int)
    out["senal_cruda"] = (ret_ventana > umbral_normalizado).astype(int)
    return out


def generate_signals(df, hora_ancla, k_ventana, umbral_atr, atr_periodo, hold_bars):
    close = df["close"]
    low = df["low"]

    atr = _atr(df, atr_periodo)
    ret_ventana = close / close.shift(k_ventana) - 1.0
    umbral_normalizado = umbral_atr * (atr / close)
    es_barra_ancla = df.index.hour == hora_ancla

    condicion_entrada = (
        es_barra_ancla
        & (ret_ventana > umbral_normalizado)
        & atr.notna()
        & ret_ventana.notna()
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    low_vals = low.values
    cond_vals = condicion_entrada.values

    posicion_abierta = False
    barras_en_posicion = 0
    minimo_entrada = -np.inf
    idx_entrada = -1

    for i in range(n):
        if posicion_abierta:
            barras_en_posicion += 1
            salir_por_tiempo = barras_en_posicion >= hold_bars
            salir_por_retroceso = low_vals[i] < minimo_entrada
            if salir_por_tiempo or salir_por_retroceso:
                exits[i] = True
                posicion_abierta = False
                barras_en_posicion = 0
                minimo_entrada = -np.inf
                idx_entrada = -1
            continue

        if cond_vals[i]:
            entries[i] = True
            posicion_abierta = True
            barras_en_posicion = 0
            minimo_entrada = low_vals[i]
            idx_entrada = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits