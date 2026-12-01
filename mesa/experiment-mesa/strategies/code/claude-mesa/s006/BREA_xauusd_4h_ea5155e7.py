import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (12, 60, "int"),
    "r_comp": (0.6, 0.95, "float"),
    "hold_max": (30, 70, "int"),
    "w_exit": (10, 28, "int"),
}


def indicators(df, n_canal, r_comp, hold_max, w_exit):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    tr_short = tr.rolling(window=8, min_periods=8).mean()
    tr_long = tr.rolling(window=120, min_periods=120).mean()
    compresion_ratio = tr_short / tr_long

    # Techo de cierres del canal: maximo de close(i-1)..close(i-n_canal)
    techo_cierre = close.shift(1).rolling(window=n_canal, min_periods=n_canal).max()

    # Piso de minimos para la salida: minimo de low(i-1)..low(i-w_exit)
    piso_low = low.shift(1).rolling(window=w_exit, min_periods=w_exit).min()

    # Compresion medida SOLO con barras cerradas hasta i-1
    compresion_prev = compresion_ratio.shift(1)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["tr_short_mean"] = tr_short
    out["tr_long_mean"] = tr_long
    out["compresion_ratio"] = compresion_ratio
    out["compresion_prev"] = compresion_prev
    out["techo_cierre"] = techo_cierre
    out["piso_low"] = piso_low

    return out


def generate_signals(df, n_canal, r_comp, hold_max, w_exit):
    close = df["close"]
    idx = df.index

    ind = indicators(df, n_canal, r_comp, hold_max, w_exit)
    techo_cierre = ind["techo_cierre"]
    piso_low = ind["piso_low"]
    compresion_prev = ind["compresion_prev"]

    hora = pd.Series(idx, index=idx).apply(
        lambda ts: ts.hour if hasattr(ts, "hour") else -1
    )
    es_medianoche = hora == 0

    cond_quiebre = close > techo_cierre
    cond_compresion = compresion_prev < r_comp
    senal_bruta = (cond_quiebre & cond_compresion).fillna(False)

    # No se abre en barras de medianoche; se reevalua en la barra siguiente
    # y solo se abre si sigue cumpliendose (es decir, se bloquea solo esa barra)
    permite_entrada = senal_bruta & (~es_medianoche)

    n = len(idx)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    close_vals = close.values
    piso_vals = piso_low.values
    permite_vals = permite_entrada.values
    es_medianoche_vals = es_medianoche.values

    en_posicion = False
    barra_entrada = -1

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada
            cond_salida_nivel = False
            if i > barra_entrada and not np.isnan(piso_vals[i]):
                cond_salida_nivel = close_vals[i] < piso_vals[i]
            cond_salida_tiempo = barras_transcurridas >= hold_max

            dispara_salida = (i > barra_entrada) and (cond_salida_nivel or cond_salida_tiempo)

            if dispara_salida:
                if es_medianoche_vals[i]:
                    # se pospone: no se cierra esta barra, se marca pendiente
                    # se intentara cerrar en la siguiente barra (04:00) directamente
                    # dado que la condicion de tiempo/nivel seguira siendo verdadera
                    # (tiempo transcurrido solo crece, y el nivel se re-evalua)
                    pass
                else:
                    salidas[i] = True
                    en_posicion = False
                    barra_entrada = -1
        else:
            if permite_vals[i]:
                entradas[i] = True
                en_posicion = True
                barra_entrada = i

    entradas_series = pd.Series(entradas, index=idx)
    salidas_series = pd.Series(salidas, index=idx)

    return entradas_series, salidas_series