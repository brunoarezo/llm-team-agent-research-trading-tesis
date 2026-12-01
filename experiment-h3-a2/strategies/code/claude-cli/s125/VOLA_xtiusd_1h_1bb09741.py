import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 40, "int"),
    "comp_pct": (10.0, 40.0, "float"),
    "break_n": (10, 40, "int"),
    "k_atr": (1.5, 5.0, "float"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, vol_n, comp_pct, break_n, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()

    # percentil de la volatilidad realizada dentro de una ventana de 500 barras (rolling, sin mirar al futuro)
    vol_rank_pct = realized_vol.rolling(500, min_periods=vol_n).rank(pct=True) * 100.0
    is_compressed = vol_rank_pct <= comp_pct

    # máximo de high de las break_n barras previas a la barra actual (excluye la barra actual)
    prior_high_max = high.shift(1).rolling(break_n).max()

    # ATR clásico (Wilder-like con media móvil simple) sobre atr_n barras (reutiliza break_n para no pasar de 5 params)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(vol_n).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_rank_pct"] = vol_rank_pct
    out["is_compressed"] = is_compressed
    out["prior_high_max"] = prior_high_max
    out["atr"] = atr
    return out


def generate_signals(df, vol_n, comp_pct, break_n, k_atr, hold_max):
    close = df["close"]
    ind = indicators(df, vol_n, comp_pct, break_n, k_atr, hold_max)

    is_compressed_prev = ind["is_compressed"].shift(1)
    prior_high_max = ind["prior_high_max"]

    # señal de ruptura en barra t: compresión en t-1 y close de t rompe el máximo previo
    breakout_signal = is_compressed_prev.fillna(False) & (close > prior_high_max)

    # confirmación de persistencia: se entra en t+1 solo si esa barra sigue por encima
    # del máximo de ruptura que activó la señal en t (nivel fijado en t, conocido en t+1)
    confirm_level = prior_high_max.where(breakout_signal).shift(1)
    breakout_signal_prev = breakout_signal.shift(1).fillna(False)
    entries = breakout_signal_prev & (close > confirm_level)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    running_max_close = -np.inf
    atr_vals = ind["atr"].values
    close_vals = close.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            running_max_close = max(running_max_close, close_vals[i])
            atr_i = atr_vals[i]
            stop_hit = False
            if not np.isnan(atr_i):
                trailing_stop = running_max_close - k_atr * atr_i
                if close_vals[i] < trailing_stop:
                    stop_hit = True
            time_hit = (i - entry_idx) >= hold_max
            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                running_max_close = -np.inf
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            running_max_close = close_vals[i]

    return entries, exits