import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.2, 3.5, "float"),
    "lower_third": (0.15, 0.45, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, exp_mult, lower_third, hold_bars, stop_atr):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    # rango de la barra propio (para localizar el cierre dentro de él)
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / bar_range  # 0 = cierre en el low, 1 = en el high

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["tr_over_atr"] = tr / atr
    out["close_pos"] = close_pos
    return out


def generate_signals(df, atr_n, exp_mult, lower_third, hold_bars, stop_atr):
    ind = indicators(df, atr_n, exp_mult, lower_third, hold_bars, stop_atr)

    tr_over_atr = ind["tr_over_atr"]
    close_pos = ind["close_pos"]

    # Condición de entrada: expansión extrema de rango con cierre forzado
    # hacia el tercio inferior de la propia barra (venta forzada de dealers).
    expansion_extrema = tr_over_atr > exp_mult
    cierre_forzado_abajo = close_pos < lower_third
    entry_signal = (expansion_extrema & cierre_forzado_abajo).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    entry_sig_arr = entry_signal.to_numpy()

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entry_sig_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high[i]
                entry_low = low[i]
                entry_atr = atr_arr[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            stop_level = entry_low - stop_atr * entry_atr if not np.isnan(entry_atr) else -np.inf
            hit_target = close[i] > entry_high
            hit_stop = close[i] < stop_level
            hit_time = bars_in_trade >= hold_bars

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan
                entry_atr = np.nan
                bars_in_trade = 0

    return entries, exits