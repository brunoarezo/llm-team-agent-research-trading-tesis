import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (1.0, 3.0, "float"),
    "wait_max": (1, 10, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, atr_n, k_atr, wait_max, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    # ATR conocido ANTES de la barra actual, para que el propio desplazamiento
    # de la barra de clímax no infle el umbral que la detecta.
    atr_prev = atr.shift(1)

    ret = close.pct_change()

    # Volumen de tics (proxy: volume) de barras estrictamente anteriores.
    vol_max_prev = volume.shift(1).rolling(atr_n, min_periods=atr_n).max()
    vol_mean = volume.rolling(atr_n, min_periods=atr_n).mean()

    climax_threshold = -k_atr * (atr_prev / prev_close)
    is_climax = (ret < climax_threshold) & (volume > vol_max_prev)
    is_climax = is_climax.fillna(False)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["climax_threshold"] = climax_threshold
    out["tick_vol_mean"] = vol_mean
    out["tick_vol_max_prev"] = vol_max_prev
    out["is_climax"] = is_climax.astype(int)
    return out


def generate_signals(df, atr_n, k_atr, wait_max, hold_max):
    ind = indicators(df, atr_n, k_atr, wait_max, hold_max)

    close_arr = df["close"].to_numpy()
    volume_arr = df["volume"].to_numpy()
    vol_mean_arr = ind["tick_vol_mean"].to_numpy()
    climax_arr = ind["is_climax"].to_numpy().astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending = False
    pending_count = 0
    climax_close_level = np.nan
    entry_bar_count = 0

    for t in range(n):
        if in_position:
            entry_bar_count += 1
            if close_arr[t] > climax_close_level or entry_bar_count >= hold_max:
                exits[t] = True
                in_position = False
        elif pending:
            pending_count += 1
            vm = vol_mean_arr[t]
            if not np.isnan(vm) and volume_arr[t] < vm:
                entries[t] = True
                in_position = True
                entry_bar_count = 0
                pending = False
            elif pending_count >= wait_max:
                pending = False

        if not in_position and not pending:
            if climax_arr[t]:
                pending = True
                pending_count = 0
                climax_close_level = close_arr[t]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s