import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "impulso_n": (2, 10, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "vol_mult": (0.8, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, atr_n, impulso_n, k_atr, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # cambio acumulado absoluto en las ultimas impulso_n barras (en unidades de precio,
    # comparable directamente con el ATR)
    chg_n = close - close.shift(impulso_n)

    vol_sum_n = volume.rolling(impulso_n, min_periods=impulso_n).sum()
    vol_mean_atr = volume.rolling(atr_n, min_periods=atr_n).mean()

    rng = (high - low).replace(0.0, np.nan)
    pos_in_range = (close - low) / rng
    pos_in_range = pos_in_range.fillna(0.5)

    sma_impulso = close.rolling(impulso_n, min_periods=impulso_n).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "chg_n": chg_n,
            "vol_sum_n": vol_sum_n,
            "vol_mean_atr": vol_mean_atr,
            "pos_in_range": pos_in_range,
            "sma_impulso": sma_impulso,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, impulso_n, k_atr, vol_mult, hold_max):
    ind = indicators(df, atr_n, impulso_n, k_atr, vol_mult, hold_max)
    close = df["close"]

    # Todas las magnitudes de entrada usan barras cerradas y se desplazan una
    # barra adicional para no usar informacion no disponible en el momento
    # de decidir la entrada.
    atr_s = ind["atr"].shift(1)
    chg_s = ind["chg_n"].shift(1)
    vol_sum_s = ind["vol_sum_n"].shift(1)
    vol_mean_s = ind["vol_mean_atr"].shift(1)
    pos_s = ind["pos_in_range"].shift(1)

    cond_a = chg_s < (-k_atr * atr_s)
    cond_b = vol_sum_s > (vol_mult * vol_mean_s * impulso_n)
    cond_c = pos_s < (1.0 / 3.0)

    entry_cond = (cond_a & cond_b & cond_c).fillna(False).to_numpy()

    sma_impulso = ind["sma_impulso"].to_numpy()
    close_arr = close.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
        else:
            recovered = (
                not np.isnan(sma_impulso[i]) and close_arr[i] > sma_impulso[i]
            )
            timed_out = (i - entry_idx) >= hold_max
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits