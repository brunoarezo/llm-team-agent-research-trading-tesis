import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "nr_n": (4, 20, "int"),
    "compresion_mult": (0.3, 1.2, "float"),
    "ventana_bars": (5, 40, "int"),
    "hold_bars": (5, 60, "int"),
    "median_window": (20, 100, "int"),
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


def indicators(df, nr_n, compresion_mult, ventana_bars, hold_bars, median_window):
    # ventana_bars y hold_bars no alteran el cálculo de compresión en sí,
    # se declaran para respetar el contrato y se usan en generate_signals.
    true_range = _true_range(df)

    # Rango verdadero mínimo de las últimas nr_n barras (incluida la actual),
    # calculado solo con datos pasados/actuales (trailing).
    tr_min_nr = true_range.rolling(nr_n, min_periods=nr_n).min()

    # Mediana de referencia del rango verdadero sobre una ventana amplia,
    # también trailing (sin centrar ni mirar al futuro).
    tr_median_ref = true_range.rolling(median_window, min_periods=median_window).median()

    umbral_compresion = compresion_mult * tr_median_ref

    # Barra "NR-n generalizada": su TR es el mínimo de la ventana nr_n
    # y además está por debajo del umbral de compresión respecto a la mediana.
    es_min_ventana = true_range <= tr_min_nr
    bajo_umbral = true_range < umbral_compresion
    is_compressed = (es_min_ventana & bajo_umbral).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["tr_min_nr"] = tr_min_nr
    out["tr_median_ref"] = tr_median_ref
    out["umbral_compresion"] = umbral_compresion
    out["is_compressed_bar"] = is_compressed.astype(int)
    return out


def generate_signals(df, nr_n, compresion_mult, ventana_bars, hold_bars, median_window):
    ind = indicators(df, nr_n, compresion_mult, ventana_bars, hold_bars, median_window)
    is_nr = ind["is_compressed_bar"].astype(bool).to_numpy()

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Setups activos: lista de (high_barra_comprimida, low_barra_comprimida, barra_expiracion)
    active_setups = []
    in_position = False
    stop_low = None
    hold_until = None

    for t in range(n):
        # 1) Gestionar salida de una posición abierta (usa solo datos de t)
        if in_position:
            if close[t] < stop_low or t >= hold_until:
                exits[t] = True
                in_position = False
                stop_low = None
                hold_until = None

        # 2) Descartar setups cuya ventana de ruptura ya expiró
        active_setups = [s for s in active_setups if s[2] >= t]

        # 3) Buscar ruptura al cierre sobre el high de alguna barra comprimida activa
        if not in_position:
            triggered = None
            for s in active_setups:
                if close[t] > s[0]:
                    triggered = s
                    break
            if triggered is not None:
                entries[t] = True
                in_position = True
                stop_low = triggered[1]
                hold_until = t + hold_bars
                active_setups.remove(triggered)

        # 4) Si la barra actual es NR-n comprimida, registrar nuevo setup
        #    (solo disponible para rupturas en barras futuras, no en esta misma)
        if is_nr[t]:
            active_setups.append((high[t], low[t], t + ventana_bars))

    entradas = pd.Series(entries, index=df.index)
    salidas = pd.Series(exits, index=df.index)
    return entradas, salidas