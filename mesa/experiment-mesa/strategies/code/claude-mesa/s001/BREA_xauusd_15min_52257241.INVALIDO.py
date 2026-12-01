import numpy as np
import pandas as pd

PARAM_SPACE = {
    "q_comp": (0.05, 0.35, "float"),
    "trail_atr": (4.0, 24.0, "float"),
}

RANGE_WINDOW = 96        # ventana de rango de la jornada (constante del mecanismo)
QUANTILE_WINDOW = 8000   # ventana del cuantil de compresion (constante del mecanismo)
REFRACTORY = 240         # periodo refractario entre entradas (constante del mecanismo)
ATR_WINDOW = 96          # ventana de ATR usada en la salida (constante del mecanismo)


def _atr(df, window):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def indicators(df, q_comp, trail_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # rango/comp de la barra t usan SOLO las 96 barras cerradas que terminan en t-1
    roll_high = high.rolling(RANGE_WINDOW, min_periods=RANGE_WINDOW).max().shift(1)
    roll_low = low.rolling(RANGE_WINDOW, min_periods=RANGE_WINDOW).min().shift(1)
    prev_close = close.shift(1)

    rango = roll_high - roll_low
    comp = rango / prev_close

    # Qc[t] = cuantil q_comp de comp sobre las barras t-8000..t-1, excluyendo la barra t.
    # min_periods mas chico que la ventana completa evita que el cuantil quede en NaN
    # durante casi toda la historia disponible (bug que impedia disparar la senal).
    min_periods_q = max(int(QUANTILE_WINDOW * 0.25), RANGE_WINDOW * 2)
    qc = comp.shift(1).rolling(QUANTILE_WINDOW, min_periods=min_periods_q).quantile(q_comp)

    atr96 = _atr(df, ATR_WINDOW)

    out = pd.DataFrame(index=df.index)
    out["breakout_level"] = roll_high
    out["comp"] = comp
    out["qc"] = qc
    out["atr96"] = atr96
    out["trail_dist"] = trail_atr * atr96
    return out


def generate_signals(df, q_comp, trail_atr):
    ind = indicators(df, q_comp, trail_atr)
    close = df["close"]

    breakout_level = ind["breakout_level"]
    comp = ind["comp"]
    qc = ind["qc"]
    atr96 = ind["atr96"]

    # El evento de ruptura compara close[t] contra el nivel de ruptura en t,
    # pero la condicion de compresion se evalua en t-1 (comp[t-1] <= Qc[t-1]),
    # exactamente como define el mecanismo: el estado de compresion es el de
    # la barra anterior, la ruptura es lo que ocurre en t.
    comp_lag1 = comp.shift(1)
    qc_lag1 = qc.shift(1)

    valid = breakout_level.notna() & comp_lag1.notna() & qc_lag1.notna() & atr96.notna()
    raw_event = (close > breakout_level) & (comp_lag1 <= qc_lag1) & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    atr_vals = atr96.to_numpy()
    raw_vals = raw_event.to_numpy()

    in_position = False
    max_close = -np.inf
    last_entry_idx = -REFRACTORY - 1

    for i in range(n):
        c = close_vals[i]

        if in_position:
            if c > max_close:
                max_close = c
            a = atr_vals[i]
            if not np.isnan(a):
                stop_level = max_close - trail_atr * a
                if c <= stop_level:
                    exits[i] = True
                    in_position = False
                    max_close = -np.inf
                    continue

        if not in_position and raw_vals[i] and (i - last_entry_idx) > REFRACTORY:
            entries[i] = True
            in_position = True
            max_close = c
            last_entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits