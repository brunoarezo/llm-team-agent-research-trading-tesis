import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "comp_pct": (5.0, 40.0, "float"),
    "breakout_n": (5, 40, "int"),
    "exit_ma": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}

_PCT_WINDOW = 250  # ventana fija para el percentil de volatilidad (no es libre)


def _rolling_percentile_of_last(x):
    # percentil (0-100) del último valor de la ventana respecto a la propia ventana
    last = x[-1]
    if np.isnan(last):
        return np.nan
    valid = x[~np.isnan(x)]
    if valid.size == 0:
        return np.nan
    return 100.0 * (valid <= last).mean()


def indicators(df, vol_n, comp_pct, breakout_n, exit_ma, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    # volatilidad realizada calculada "hasta la barra anterior": se desplaza
    # una barra para que, en la barra actual, solo se use información ya
    # conocida antes de que dicha barra cierre.
    vol_real_raw = log_ret.rolling(vol_n).std()
    vol_hist = vol_real_raw.shift(1)

    vol_pct = vol_hist.rolling(_PCT_WINDOW).apply(
        _rolling_percentile_of_last, raw=True
    )

    # nivel de ruptura: máximo de los cierres previos, desplazado una barra
    breakout_level = close.rolling(breakout_n).max().shift(1)

    sma_exit = close.rolling(exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_real"] = vol_real_raw
    out["vol_hist"] = vol_hist
    out["vol_pct"] = vol_pct
    out["breakout_level"] = breakout_level
    out["sma_exit"] = sma_exit
    out["comp_flag"] = (vol_pct <= comp_pct).astype(float)
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, vol_n, comp_pct, breakout_n, exit_ma, hold_max):
    ind = indicators(df, vol_n, comp_pct, breakout_n, exit_ma, hold_max)

    close = df["close"]
    log_ret = ind["log_ret"]
    comp_flag = ind["vol_pct"] <= comp_pct
    breakout_ok = close > ind["breakout_level"]
    raw_entry = (comp_flag & (log_ret > 0) & breakout_ok).fillna(False).to_numpy()

    sma_exit = ind["sma_exit"].to_numpy()
    close_arr = close.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            below_ma = (not np.isnan(sma_exit[i])) and (close_arr[i] < sma_exit[i])
            time_out = bars_in_pos >= hold_max
            if below_ma or time_out:
                exits[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits