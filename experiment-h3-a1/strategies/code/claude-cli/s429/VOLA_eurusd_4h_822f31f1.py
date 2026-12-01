import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_win": (6, 48, "int"),
    "vol_pct": (60, 95, "int"),
    "decay_win": (2, 20, "int"),
    "range_win": (15, 120, "int"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, vol_win, vol_pct, decay_win, range_win, max_hold):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    # Volatilidad realizada (desviación típica de retornos log) en ventana vol_win
    rv = log_ret.rolling(vol_win).std()

    # Percentil de rv respecto a sus últimas 500 barras (rolling, sin mirar al futuro)
    lookback = 500
    rv_pct_rank = rv.rolling(lookback, min_periods=vol_win).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    ) * 100

    # Valor de rv hace decay_win barras (para detectar que el pico ya cedió)
    rv_prev = rv.shift(decay_win)

    # Rango de las últimas range_win barras (sin la barra actual incluida de forma adelantada;
    # rolling con ventana cerrada en la barra actual, no centrada)
    roll_high = df["high"].rolling(range_win).max()
    roll_low = df["low"].rolling(range_win).min()
    range_width = roll_high - roll_low
    # posición del cierre dentro del rango [0,1]
    close_pos_in_range = (close - roll_low) / range_width.replace(0, np.nan)

    # media móvil del rango (sobre el close) usada para la salida por normalización
    range_sma = close.rolling(range_win).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_pct_rank"] = rv_pct_rank
    out["rv_prev"] = rv_prev
    out["close_pos_in_range"] = close_pos_in_range
    out["range_sma"] = range_sma
    return out


def generate_signals(df, vol_win, vol_pct, decay_win, range_win, max_hold):
    ind = indicators(df, vol_win, vol_pct, decay_win, range_win, max_hold)
    close = df["close"]

    rv = ind["rv"]
    rv_pct_rank = ind["rv_pct_rank"]
    rv_prev = ind["rv_prev"]
    close_pos_in_range = ind["close_pos_in_range"]
    range_sma = ind["range_sma"]

    valid = rv.notna() & rv_pct_rank.notna() & rv_prev.notna() & close_pos_in_range.notna() & range_sma.notna()

    cond_regime = rv_pct_rank > vol_pct          # régimen de estrés (percentil alto)
    cond_decay = rv < rv_prev                     # el pico ya cedió respecto a decay_win barras antes
    cond_low_third = close_pos_in_range < (1.0 / 3.0)  # cierre en tercio inferior del rango

    entry_signal = valid & cond_regime & cond_decay & cond_low_third

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_rv = np.nan

    rv_vals = rv.values
    close_vals = close.values
    range_sma_vals = range_sma.values
    entry_signal_vals = entry_signal.values

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_rv = rv_vals[i]
        else:
            held = i - entry_idx
            cur_rv = rv_vals[i]
            protective_break = (not np.isnan(cur_rv)) and (not np.isnan(entry_rv)) and (cur_rv > entry_rv * 1.5)
            normalized = (not np.isnan(range_sma_vals[i])) and (close_vals[i] > range_sma_vals[i])
            timed_out = held >= max_hold

            if protective_break or normalized or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_rv = np.nan

    return entries, exits