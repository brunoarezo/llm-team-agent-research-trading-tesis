import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 30, "int"),        # ventana para el rango verdadero medio
    "k_compresion": (0.2, 0.9, "float"),  # umbral relativo de contraccion
    "min_barras": (2, 10, "int"),     # barras consecutivas de contraccion exigidas
    "n_ma": (10, 50, "int"),          # media movil de alineacion con la deriva
    "hold_bars": (5, 30, "int"),      # barras maximas en posicion
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_rango, k_compresion, min_barras, n_ma, hold_bars):
    tr = _true_range(df)
    rango_medio = tr.rolling(n_rango, min_periods=n_rango).mean()
    sma = df["close"].rolling(n_ma, min_periods=n_ma).mean()

    comprimido = (tr < (k_compresion * rango_medio)).astype(float)
    consecutivas_comprimidas = comprimido.rolling(
        min_barras, min_periods=min_barras
    ).sum()

    objetivo_avance = k_compresion * rango_medio * 3.0
    ventana_hold = pd.Series(float(hold_bars), index=df.index)

    out = pd.DataFrame(
        {
            "tr": tr,
            "rango_medio": rango_medio,
            "sma": sma,
            "comprimido": comprimido,
            "consecutivas_comprimidas": consecutivas_comprimidas,
            "objetivo_avance": objetivo_avance,
            "ventana_hold": ventana_hold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rango, k_compresion, min_barras, n_ma, hold_bars):
    ind = indicators(df, n_rango, k_compresion, min_barras, n_ma, hold_bars)

    tr = ind["tr"].to_numpy()
    rango_medio = ind["rango_medio"].to_numpy()
    sma = ind["sma"].to_numpy()
    consecutivas = ind["consecutivas_comprimidas"].to_numpy()

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    señal_entrada_valida = (
        ~np.isnan(rango_medio)
        & ~np.isnan(sma)
        & ~np.isnan(consecutivas)
        & (consecutivas >= min_barras)
        & (close > sma)
    )

    in_position = False
    entry_price = 0.0
    entry_rango_medio = 0.0
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            avance = close[i] - entry_price
            objetivo = k_compresion * entry_rango_medio * 3.0

            cond_objetivo = (not np.isnan(entry_rango_medio)) and (avance > objetivo)
            cond_tiempo = bars_since_entry >= hold_bars

            cond_expansion = False
            if not np.isnan(rango_medio[i]):
                punto_medio = (high[i] + low[i]) / 2.0
                if tr[i] > 2.0 * rango_medio[i] and close[i] < punto_medio:
                    cond_expansion = True

            if cond_objetivo or cond_tiempo or cond_expansion:
                exits[i] = True
                in_position = False
        else:
            if señal_entrada_valida[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_rango_medio = rango_medio[i]
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits