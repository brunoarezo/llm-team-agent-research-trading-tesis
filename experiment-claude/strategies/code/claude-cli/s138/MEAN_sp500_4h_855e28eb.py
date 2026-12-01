import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_atr": (0.3, 3.0, "float"),
    "banda_n": (10, 40, "int"),
    "banda_k": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
    "sma_largo": (100, 300, "int"),
}


def indicators(df, caida_atr, banda_n, banda_k, hold_max, sma_largo):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # True Range y ATR(14) fijo, tal como especifica la idea.
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    # ATR conocido en la barra anterior al inicio de la secuencia de 2 caídas.
    atr_prev = atr.shift(2)

    # Retorno acumulado (en puntos de precio) de las dos barras de caída,
    # medido de cierre a cierre, usando solo datos ya cerrados.
    ret2 = close - close.shift(2)

    # Banda de Bollinger sobre 'banda_n' barras.
    sma_banda = close.rolling(banda_n, min_periods=banda_n).mean()
    std_banda = close.rolling(banda_n, min_periods=banda_n).std(ddof=0)
    lower_band = sma_banda - banda_k * std_banda
    upper_band = sma_banda + banda_k * std_banda

    # Filtro estructural de largo plazo.
    sma_largo_s = close.rolling(sma_largo, min_periods=sma_largo).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_prev": atr_prev,
            "ret2": ret2,
            "sma_banda": sma_banda,
            "std_banda": std_banda,
            "lower_band": lower_band,
            "upper_band": upper_band,
            "sma_largo": sma_largo_s,
        },
        index=df.index,
    )
    return out


def generate_signals(df, caida_atr, banda_n, banda_k, hold_max, sma_largo):
    ind = indicators(df, caida_atr, banda_n, banda_k, hold_max, sma_largo)
    close = df["close"]

    two_down = (close < close.shift(1)) & (close.shift(1) < close.shift(2))
    big_drop = ind["ret2"] < (-caida_atr * ind["atr_prev"])
    below_band = close < ind["lower_band"]
    above_structural = close > ind["sma_largo"]

    entries_raw = (two_down & big_drop & below_band & above_structural).fillna(False)

    sma_banda = ind["sma_banda"]
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    sma_banda_vals = sma_banda.values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            sma_i = sma_banda_vals[i]
            recovered = (not np.isnan(sma_i)) and (close_vals[i] >= sma_i)
            timed_out = bars_in_trade >= hold_max
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if (not in_position) and entries_raw_vals[i]:
            entries_arr[i] = True
            in_position = True
            bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits