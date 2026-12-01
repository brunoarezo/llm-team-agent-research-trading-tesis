import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 22, "int"),
    "atr_n": (4, 16, "int"),
    "contract_lookback_days": (10, 40, "int"),
    "hold_bars": (4, 16, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hora_cierre, atr_n, contract_lookback_days, hold_bars, stop_atr):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bars_per_day = 24
    window_bars = int(contract_lookback_days * bars_per_day)
    window_bars = max(window_bars, atr_n * 2)

    # Mediana rodante de las últimas contract_lookback_days*24 barras del propio ATR,
    # excluyendo la barra actual (shift(1)) para no usar información futura.
    atr_median = atr.shift(1).rolling(window_bars, min_periods=window_bars).median()

    is_close_hour = (df.index.hour == hora_cierre).astype(int)
    is_close_hour = pd.Series(is_close_hour, index=df.index)

    contracted = (atr < atr_median).astype(int)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_median_ref"] = atr_median
    out["is_close_hour"] = is_close_hour
    out["contracted"] = contracted
    return out


def generate_signals(df, hora_cierre, atr_n, contract_lookback_days, hold_bars, stop_atr):
    ind = indicators(df, hora_cierre, atr_n, contract_lookback_days, hold_bars, stop_atr)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_close_hour = ind["is_close_hour"].astype(bool)
    contracted = ind["contracted"].astype(bool)
    valid = ind["atr"].notna() & ind["atr_median_ref"].notna()

    entry_condition = is_close_hour & contracted & valid
    entries = entry_condition

    entry_idx = np.flatnonzero(entry_condition.to_numpy())

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr_arr = ind["atr"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in entry_idx:
        entry_low = low[i]
        entry_atr = atr_arr[i]
        if np.isnan(entry_atr):
            continue
        stop_level = entry_low - stop_atr * entry_atr

        time_exit_idx = i + hold_bars
        stop_hit_idx = None
        # Buscar si el precio cae por debajo del stop en las barras posteriores
        # a la entrada, sin exceder la salida por tiempo.
        end_search = min(time_exit_idx, n - 1)
        for j in range(i + 1, end_search + 1):
            if close[j] < stop_level:
                stop_hit_idx = j
                break

        if stop_hit_idx is not None:
            exits_arr[stop_hit_idx] = True
        elif time_exit_idx < n:
            exits_arr[time_exit_idx] = True
        else:
            exits_arr[n - 1] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits