import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),        # longitud de la SMA de tendencia y de la ventana de mediana del ATR
    "atr_n": (5, 30, "int"),        # longitud del ATR (rango medio por barra)
    "comp_k": (0.3, 1.0, "float"),  # umbral de compresión: ATR < comp_k * mediana(ATR)
    "exp_k": (1.0, 2.5, "float"),   # umbral de expansión: ATR > exp_k * mediana(ATR)
    "hold_max": (5, 80, "int"),     # barras máximas en posición
}


def indicators(df, ma_n, atr_n, comp_k, exp_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    sma = close.rolling(ma_n, min_periods=ma_n).mean()
    slope_n = max(ma_n // 4, 1)
    sma_ref = sma.shift(slope_n)

    atr_med = atr.rolling(ma_n, min_periods=ma_n).median()

    out = pd.DataFrame(
        {
            "sma": sma,
            "sma_ref": sma_ref,
            "atr": atr,
            "atr_med": atr_med,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, atr_n, comp_k, exp_k, hold_max):
    ind = indicators(df, ma_n, atr_n, comp_k, exp_k, hold_max)
    close = df["close"]
    sma = ind["sma"]
    sma_ref = ind["sma_ref"]
    atr = ind["atr"]
    atr_med = ind["atr_med"]

    # Dirección: la media larga está por encima del precio de referencia pasado
    # (inclinada al alza) y el cierre está por encima de ella.
    uptrend = (close > sma) & (sma > sma_ref)

    # Compresión: el rango por barra está por debajo de su normal reciente
    # dentro de la propia tendencia (oferta mecánica absorbiendo demanda).
    compressed = atr < (comp_k * atr_med)

    # Expansión: la fase de absorción terminó, la prima ya se cobró.
    expanded = atr > (exp_k * atr_med)

    # La tendencia que justificaba la posición dejó de existir.
    trend_broken = close < sma

    entry_cond = (uptrend & compressed).fillna(False).to_numpy()
    exit_signal_cond = (trend_broken | expanded).fillna(False).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_signal_cond[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits