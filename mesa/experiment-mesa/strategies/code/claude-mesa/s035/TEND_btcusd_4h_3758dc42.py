import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "thr_mom": (0.3, 2.0, "float"),
    "stretch_cap": (0.5, 4.5, "float"),
    "n_sma": (10, 80, "int"),
    "hold_max": (6, 72, "int"),
}


def indicators(df, thr_mom, stretch_cap, n_sma, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    n_mom = 30
    n_atr = 20
    n_exit_sma = 60

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr20 = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atrpct = atr20 / close

    log_ret_30 = np.log(close / close.shift(n_mom))
    denom = atrpct * math.sqrt(n_mom)
    mom = log_ret_30 / denom.replace(0, np.nan)

    sma_n = close.rolling(window=n_sma, min_periods=n_sma).mean()
    stretch = (close - sma_n) / atr20.replace(0, np.nan)

    sma_exit = close.rolling(window=n_exit_sma, min_periods=n_exit_sma).mean()

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["atrpct"] = atrpct
    out["mom"] = mom
    out["sma_n"] = sma_n
    out["stretch"] = stretch
    out["sma_exit"] = sma_exit
    out["close"] = close
    return out


def generate_signals(df, thr_mom, stretch_cap, n_sma, hold_max):
    ind = indicators(df, thr_mom, stretch_cap, n_sma, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    mom = ind["mom"].to_numpy()
    stretch = ind["stretch"].to_numpy()
    close = ind["close"].to_numpy()
    sma_exit = ind["sma_exit"].to_numpy()

    # Señal cruda al cierre de cada barra (se ejecutará en la apertura
    # de la barra siguiente, ya desplazado un paso para respetar que no
    # se usa información futura y la ejecución es en la barra posterior
    # al cierre evaluado).
    raw_entry_signal = (mom >= thr_mom) & (stretch >= 0.0) & (stretch <= stretch_cap)
    raw_trend_loss_signal = close < sma_exit

    in_position = False
    entry_bar_idx = -1

    for i in range(n):
        if not in_position:
            # ¿La barra anterior (cierre) disparó una entrada?
            # La ejecución ocurre en la apertura de la barra actual (i),
            # evaluada sobre el cierre de la barra i-1.
            if i >= 1 and raw_entry_signal[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_bar_idx = i
                continue
        else:
            closed_by_trend = False
            if i >= 1 and raw_trend_loss_signal[i - 1]:
                closed_by_trend = True

            closed_by_hold = (i == entry_bar_idx + hold_max)

            if closed_by_trend or closed_by_hold:
                exits.iloc[i] = True
                in_position = False
                entry_bar_idx = -1

    return entries, exits