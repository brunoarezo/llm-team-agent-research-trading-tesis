import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 25, "int"),
    "compresion_lookback": (30, 150, "int"),
    "compresion_pct": (0.10, 0.40, "float"),
    "breakout_n": (10, 40, "int"),
    "fallo_barras": (2, 10, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, compresion_lookback, compresion_pct, breakout_n, fallo_barras):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # percentil del ATR actual dentro de su propia historia reciente (sin mirar al futuro)
    atr_percentil = atr.rolling(compresion_lookback, min_periods=compresion_lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )
    atr_mediana = atr.rolling(compresion_lookback, min_periods=compresion_lookback).median()

    max_n = df["high"].rolling(breakout_n, min_periods=breakout_n).max()
    media_n = df["close"].rolling(breakout_n, min_periods=breakout_n).mean()

    rango_barra = (df["high"] - df["low"]).replace(0, np.nan)
    posicion_cierre = (df["close"] - df["low"]) / rango_barra

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentil"] = atr_percentil
    out["atr_mediana"] = atr_mediana
    out["max_n"] = max_n
    out["media_n"] = media_n
    out["posicion_cierre"] = posicion_cierre
    return out


def generate_signals(df, atr_n, compresion_lookback, compresion_pct, breakout_n, fallo_barras):
    ind = indicators(df, atr_n, compresion_lookback, compresion_pct, breakout_n, fallo_barras)

    # Compresion medida en la barra ANTERIOR a la ruptura (shift(1)) para no usar
    # informacion de la propia barra de senal.
    compresion_prev = ind["atr_percentil"].shift(1) <= compresion_pct
    max_n_prev = ind["max_n"].shift(1)

    ruptura = df["close"] > max_n_prev
    cierre_extremo = ind["posicion_cierre"] >= 0.75

    entries = (compresion_prev & ruptura & cierre_extremo).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    close_vals = df["close"].values
    low_vals = df["low"].values
    atr_vals = ind["atr"].values
    atr_mediana_vals = ind["atr_mediana"].values
    media_n_vals = ind["media_n"].values

    for idx in entry_idx:
        entry_high = df["high"].values[idx]
        entry_low = low_vals[idx]

        exit_idx = None
        # 1) fallo de continuacion: en las siguientes fallo_barras barras,
        #    el cierre no supera el maximo de la barra de entrada
        limite = min(idx + fallo_barras, n - 1)
        if limite > idx:
            ventana_cierre = close_vals[idx + 1: limite + 1]
            if not np.any(ventana_cierre > entry_high):
                exit_idx = limite

        # 2) stop: cierre cae por debajo del minimo de la barra de ruptura
        j = idx + 1
        while j < n:
            if close_vals[j] < entry_low:
                if exit_idx is None or j < exit_idx:
                    exit_idx = j
                break
            # 3) ATR vuelve sobre su mediana y el cierre retrocede bajo la media_n
            if (not np.isnan(atr_vals[j]) and not np.isnan(atr_mediana_vals[j])
                    and atr_vals[j] > atr_mediana_vals[j]
                    and not np.isnan(media_n_vals[j]) and close_vals[j] < media_n_vals[j]):
                if exit_idx is None or j < exit_idx:
                    exit_idx = j
                break
            if exit_idx is not None and j >= exit_idx:
                break
            j += 1

        if exit_idx is not None and exit_idx < n:
            exits.iloc[exit_idx] = True

    return entries, exits