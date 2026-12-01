import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "k_jump": (0.5, 2.0, "float"),
    "vol_cap": (6.0, 18.0, "float"),
    "hold_max": (6, 24, "int"),
}


def _core(df, k_jump, vol_cap, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = pd.Series(df.index.hour, index=df.index)
    prev_hour = hour.shift(1)

    # ATR14 tomado en t-1 (no toca la barra de señal)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()
    atr_prev = atr14.shift(1)

    # salto: contra close[t-1], salvo que t-1 sea barra de hora 00:00
    jump_normal = close - close.shift(1)
    jump_skip00 = close - close.shift(2)
    jump = jump_normal.where(prev_hour != 0, jump_skip00)

    # rv_largo_anual: std de log-retornos sobre 200 barras cerradas que terminan en t-1
    log_ret = np.log(close / close.shift(1))
    std200 = log_ret.rolling(200).std()
    rv_long_annual = std200.shift(1) * math.sqrt(1548) * 100.0

    sma10 = close.rolling(10).mean()

    hold_max_eff = int(round(hold_max / 6.0)) * 6
    if hold_max_eff < 6:
        hold_max_eff = 6

    return hour, atr_prev, jump, rv_long_annual, sma10, hold_max_eff


def indicators(df, k_jump, vol_cap, hold_max):
    hour, atr_prev, jump, rv_long_annual, sma10, hold_max_eff = _core(
        df, k_jump, vol_cap, hold_max
    )

    cond = (jump >= (k_jump * atr_prev)) & (rv_long_annual <= vol_cap)
    signal_hour = hour.isin([4, 8, 12, 16, 20])

    out = pd.DataFrame(index=df.index)
    out["atr14_prev"] = atr_prev
    out["jump"] = jump
    out["rv_long_annual"] = rv_long_annual
    out["sma10"] = sma10
    out["cond_raw"] = cond.astype(float)
    out["signal_hour"] = signal_hour.astype(float)
    out["hold_max_eff"] = float(hold_max_eff)
    return out


def generate_signals(df, k_jump, vol_cap, hold_max):
    hour, atr_prev, jump, rv_long_annual, sma10, hold_max_eff = _core(
        df, k_jump, vol_cap, hold_max
    )

    cond = ((jump >= (k_jump * atr_prev)) & (rv_long_annual <= vol_cap)).fillna(False)
    signal_hour = hour.isin([4, 8, 12, 16, 20])

    cond_arr = cond.to_numpy()
    hour_arr = hour.to_numpy()
    close_arr = close_vals = df["close"].to_numpy()
    sma10_arr = sma10.to_numpy()
    signal_hour_arr = signal_hour.to_numpy()

    n = len(df)
    raw = cond_arr & signal_hour_arr
    hour20 = hour_arr == 20
    hour00 = hour_arr == 0

    raw_h20 = raw & hour20
    raw_h20_shift = np.zeros(n, dtype=bool)
    raw_h20_shift[1:] = raw_h20[:-1]

    confirmed_h00 = raw_h20_shift & cond_arr & hour00
    entries_flag = (raw & ~hour20) | confirmed_h00
    # válido solo donde los insumos no son NaN (ya cubierto por fillna(False) en cond)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_exec_bar = -1

    for t in range(n):
        if not in_position:
            if entries_flag[t]:
                entries[t] = True
                in_position = True
                entry_exec_bar = t + 1  # ejecución en la apertura de la barra siguiente
        else:
            if t >= entry_exec_bar:
                bars_held = t - entry_exec_bar + 1
                sma_val = sma10_arr[t]
                sma_exit = (not np.isnan(sma_val)) and (close_arr[t] < sma_val)
                hold_exit = bars_held >= hold_max_eff
                if sma_exit or hold_exit:
                    exec_candidate = t + 1
                    if exec_candidate < n and hour_arr[exec_candidate] == 0:
                        if exec_candidate < n:
                            exits[exec_candidate] = True
                    else:
                        exits[t] = True
                    in_position = False
                    entry_exec_bar = -1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s