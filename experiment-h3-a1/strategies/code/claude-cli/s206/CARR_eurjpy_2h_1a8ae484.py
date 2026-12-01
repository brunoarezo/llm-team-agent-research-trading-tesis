import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 50, "int"),        # ventana de la media que define el arrastre de carry vivo
    "n_slope": (3, 20, "int"),      # barras atrás para juzgar si la media está subiendo
    "n_atr": (5, 30, "int"),        # ventana del ATR "corto" (episodio de liquidación)
    "k_vol": (1.0, 3.0, "float"),   # múltiplo del ATR de largo plazo que define liquidación en curso
    "dd_atr": (1.0, 6.0, "float"),  # múltiplos de ATR de retroceso desde el máximo intra-operación que cierran la posición
}


def indicators(df, n_ma, n_slope, n_atr, k_vol, dd_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(n_ma).mean()
    sma_slope = sma - sma.shift(n_slope)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_short = tr.rolling(n_atr).mean()
    atr_long = tr.rolling(n_atr * 4).mean()
    vol_ratio = atr_short / atr_long

    out = pd.DataFrame(
        {
            "sma": sma,
            "sma_slope": sma_slope,
            "atr_short": atr_short,
            "atr_long": atr_long,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ma, n_slope, n_atr, k_vol, dd_atr):
    ind = indicators(df, n_ma, n_slope, n_atr, k_vol, dd_atr)
    close = df["close"]

    trend_up = (close > ind["sma"]) & (ind["sma_slope"] > 0)
    calm_vol = ind["vol_ratio"] <= k_vol
    entry_cond = (trend_up & calm_vol).fillna(False).to_numpy()

    trend_break = (close < ind["sma"]).fillna(False).to_numpy()
    atr_short = ind["atr_short"].to_numpy()
    close_vals = close.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    running_max_close = -np.inf

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                running_max_close = close_vals[i]
        else:
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]

            atr_i = atr_short[i]
            dd_stop = False
            if not np.isnan(atr_i):
                dd_stop = (running_max_close - close_vals[i]) > dd_atr * atr_i

            if trend_break[i] or dd_stop:
                exits[i] = True
                in_position = False
                running_max_close = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits