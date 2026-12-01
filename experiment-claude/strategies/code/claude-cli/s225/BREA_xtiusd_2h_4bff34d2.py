import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (5, 40, "int"),
    "compresion": (0.5, 5.0, "float"),
    "exit_n": (3, 30, "int"),
    "hold_max": (5, 80, "int"),
}


def indicators(df, canal_n, compresion, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True range clásico (usa solo el cierre de la barra anterior, ya cerrada)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_n = canal_n * 3
    atr = tr.rolling(atr_n).mean()

    # Canal calculado sobre las canal_n barras que terminan en la barra actual
    canal_max = high.rolling(canal_n).max()
    canal_min = low.rolling(canal_n).min()
    canal_ancho = canal_max - canal_min

    # Clave: para juzgar "estábamos en contracción" y "dónde estaba el techo
    # a romper" se usa el estado tal como quedó en la barra PREVIA, nunca
    # el canal recalculado con la propia barra de ruptura (que al romper
    # ensancharía el canal y volvería la condición de compresión
    # auto-contradictoria con la de ruptura).
    canal_max_prev = canal_max.shift(1)
    canal_ancho_prev = canal_ancho.shift(1)
    atr_prev = atr.shift(1)

    anchura_relativa = canal_ancho_prev / atr_prev.replace(0, np.nan)

    # Mínimo de las exit_n barras previas (excluye la barra actual) para el
    # trailing stop de salida.
    exit_min = low.rolling(exit_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["canal_max"] = canal_max
    out["canal_min"] = canal_min
    out["canal_ancho"] = canal_ancho
    out["canal_max_prev"] = canal_max_prev
    out["anchura_relativa"] = anchura_relativa
    out["exit_min"] = exit_min
    return out


def generate_signals(df, canal_n, compresion, exit_n, hold_max):
    ind = indicators(df, canal_n, compresion, exit_n, hold_max)
    close = df["close"]

    compresion_activa = ind["anchura_relativa"] < compresion
    ruptura = close > ind["canal_max_prev"]

    entries_raw = (compresion_activa & ruptura).fillna(False).to_numpy()
    exit_min_vals = ind["exit_min"].to_numpy()
    close_vals = close.to_numpy()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if entries_raw[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            salir = False

            em = exit_min_vals[i]
            if not np.isnan(em) and close_vals[i] < em:
                salir = True
            if bars_in_position >= hold_max:
                salir = True

            if salir:
                exits.iat[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits