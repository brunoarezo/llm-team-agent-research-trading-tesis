import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (0.3, 3.0, "float"),
    "mult_vol": (1.0, 4.0, "float"),
    "hold_max": (3, 30, "int"),
    "stop_atr": (0.05, 0.6, "float"),
}


def indicators(df, atr_n, k_atr, mult_vol, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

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
    rng = high - low
    vol_mean = volume.rolling(atr_n, min_periods=atr_n).mean()
    bar_return = close - prev_close

    out = pd.DataFrame(
        {
            "atr": atr,
            "rng": rng,
            "vol_mean": vol_mean,
            "bar_return": bar_return,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_atr, mult_vol, hold_max, stop_atr):
    ind = indicators(df, atr_n, k_atr, mult_vol, hold_max, stop_atr)
    atr = ind["atr"]
    rng = ind["rng"]
    vol_mean = ind["vol_mean"]

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    idx = df.index
    n = len(df)

    # (1) la barra t-1 cayo fuerte: comparacion en unidades de PRECIO en ambos
    # lados (retorno absoluto vs ATR absoluto), para no mezclar escalas.
    drop_prev = close.shift(1) - close.shift(2)
    atr_prev = atr.shift(1)
    cond_drop = drop_prev < (-k_atr * atr_prev)

    # (2) esa misma barra t-1 tuvo actividad (volumen de tics) anormalmente
    # alta frente a su media reciente, usando una media que no incluye la
    # propia barra de caida como base "normal".
    vol_prev = volume.shift(1)
    volmean_base = vol_mean.shift(2)
    cond_vol = vol_prev > (mult_vol * volmean_base)

    # (3) la barra t (ya cerrada) estabiliza: cierra por encima de su apertura
    # y con rango menor que el de la barra de caida.
    cond_stabilize = (close >= open_) & (rng < rng.shift(1))

    raw_entry = (cond_drop & cond_vol & cond_stabilize).fillna(False)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    entry_signal = raw_entry.values
    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    atr_vals = atr.values

    in_position = False
    entry_i = -1
    drop_high = np.nan
    drop_low = np.nan
    atr_entry = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            if bars_held >= 1:
                c = close_vals[i]
                if c > drop_high:
                    exits.iloc[i] = True
                    in_position = False
                elif (not np.isnan(atr_entry)) and c < (drop_low - stop_atr * atr_entry):
                    exits.iloc[i] = True
                    in_position = False
                elif bars_held >= hold_max:
                    exits.iloc[i] = True
                    in_position = False

        if (not in_position) and i >= 1 and entry_signal[i]:
            entries.iloc[i] = True
            in_position = True
            entry_i = i
            drop_high = high_vals[i - 1]
            drop_low = low_vals[i - 1]
            atr_entry = atr_vals[i]

    return entries, exits