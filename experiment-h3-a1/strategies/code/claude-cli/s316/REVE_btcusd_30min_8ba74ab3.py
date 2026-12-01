import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_mult": (1.3, 3.5, "float"),
    "rango_window": (10, 60, "int"),
    "pos_cierre": (0.5, 0.9, "float"),
    "ma_window": (50, 300, "int"),
    "tp_atr": (0.5, 4.0, "float"),
}

_ATR_N = 14
_HOLD_MAX = 20


def indicators(df, rango_mult, rango_window, pos_cierre, ma_window, tp_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    mediana_rango = rango.rolling(rango_window).median()
    rango_ratio = rango / mediana_rango

    min_ventana = low.rolling(rango_window).min()
    es_minimo_ventana = (low <= min_ventana + 1e-12).astype(float)

    pos_en_rango = (close - low) / rango.replace(0, np.nan)

    sma_regimen = close.rolling(ma_window).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(_ATR_N).mean()

    out = pd.DataFrame({
        "rango": rango,
        "mediana_rango": mediana_rango,
        "rango_ratio": rango_ratio,
        "min_ventana": min_ventana,
        "es_minimo_ventana": es_minimo_ventana,
        "pos_en_rango": pos_en_rango,
        "sma_regimen": sma_regimen,
        "atr": atr,
    }, index=df.index)
    return out


def generate_signals(df, rango_mult, rango_window, pos_cierre, ma_window, tp_atr):
    ind = indicators(df, rango_mult, rango_window, pos_cierre, ma_window, tp_atr)

    close = df["close"]
    low = df["low"]

    cond_rango = ind["rango_ratio"] > rango_mult
    cond_barrida = ind["es_minimo_ventana"] > 0.5
    cond_cierre_alto = ind["pos_en_rango"] > pos_cierre
    cond_regimen = close > ind["sma_regimen"]

    señal = cond_rango & cond_barrida & cond_cierre_alto & cond_regimen
    señal = señal.fillna(False)

    entries = señal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    signal_low_shifted = low.shift(1).to_numpy()

    for i in entry_idx:
        entry_price = close_arr[i]
        atr_val = atr_arr[i]
        stop_level = signal_low_shifted[i]

        if np.isnan(atr_val) or np.isnan(stop_level):
            exits.iloc[min(i + _HOLD_MAX, n - 1)] = True
            continue

        target = entry_price + tp_atr * atr_val

        exit_j = None
        j_end = min(i + _HOLD_MAX, n - 1)
        for j in range(i + 1, j_end + 1):
            if close_arr[j] >= target:
                exit_j = j
                break
            if close_arr[j] < stop_level:
                exit_j = j
                break
        if exit_j is None:
            exit_j = j_end

        exits.iloc[exit_j] = True

    return entries, exits