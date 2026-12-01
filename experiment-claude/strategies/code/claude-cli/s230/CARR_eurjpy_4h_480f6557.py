import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),        # periodo de la media móvil de tendencia
    "pend_n": (3, 20, "int"),       # barras atrás para medir la pendiente de la MA
    "ret_bars": (2, 8, "int"),      # barras consecutivas de cierre descendente que definen el retroceso
    "hold_max": (3, 30, "int"),     # barras máximas de permanencia en la operación
}


def _consecutive_true(bool_series):
    """Cuenta, para cada barra, cuántas barras consecutivas (incluyendo la actual)
    llevan cumpliendo bool_series == True. Totalmente causal."""
    reset = (~bool_series).cumsum()
    streak = bool_series.groupby(reset).cumcount() + 1
    streak = streak.where(bool_series, 0)
    return streak.astype(int)


def indicators(df, ma_n, pend_n, ret_bars, hold_max):
    close = df["close"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    ma_slope = ma - ma.shift(pend_n)

    down_close = close < close.shift(1)
    consec_down = _consecutive_true(down_close)

    # el precio no debe perder la MA durante las ret_bars barras del retroceso
    diff_close_ma = close - ma
    diff_min_recent = diff_close_ma.rolling(ret_bars, min_periods=ret_bars).min()

    # máximo de las ret_bars+1 barras previas a la barra actual (no incluye la actual)
    breakout_level = close.rolling(ret_bars + 1, min_periods=ret_bars + 1).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_slope"] = ma_slope
    out["consec_down"] = consec_down
    out["diff_min_recent"] = diff_min_recent
    out["breakout_level"] = breakout_level
    out["diff_close_ma"] = diff_close_ma
    return out


def generate_signals(df, ma_n, pend_n, ret_bars, hold_max):
    ind = indicators(df, ma_n, pend_n, ret_bars, hold_max)

    close = df["close"]
    ma = ind["ma"]
    ma_slope = ind["ma_slope"]
    consec_down = ind["consec_down"]
    diff_min_recent = ind["diff_min_recent"]
    breakout_level = ind["breakout_level"]

    entry_cond = (
        (close > ma)
        & (ma_slope > 0)
        & (consec_down == ret_bars)
        & (diff_min_recent > 0)
        & breakout_level.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_v = close.values
    ma_v = ma.values
    entry_v = entry_cond.values
    breakout_v = breakout_level.values

    in_position = False
    bars_held = 0
    exit_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            cur_close = close_v[i]
            cur_ma = ma_v[i]

            cond_breakout = (not np.isnan(exit_level)) and (cur_close > exit_level)
            cond_hold = bars_held >= hold_max
            cond_lose_ma = (not np.isnan(cur_ma)) and (cur_close < cur_ma)

            if cond_breakout or cond_hold or cond_lose_ma:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                exit_level = np.nan
        else:
            if entry_v[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                exit_level = breakout_v[i]

    return entries, exits