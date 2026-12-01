import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (60, 200, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "trend_len": (150, 500, "int"),
    "stop_frac": (0.1, 1.5, "float"),
}


def indicators(df, vol_len, k_sigma, vol_mult, trend_len, stop_frac):
    close = df["close"]
    low = df["low"]
    high = df["high"]
    volume = df["volume"]

    ret = close.pct_change()
    sigma = ret.rolling(vol_len, min_periods=vol_len).std()
    vol_median = volume.rolling(vol_len, min_periods=vol_len).median()

    trend_ma = close.rolling(trend_len, min_periods=trend_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20, min_periods=20).mean()

    is_liquidation = (ret < -k_sigma * sigma) & (volume > vol_mult * vol_median)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["vol_median"] = vol_median
    out["trend_ma"] = trend_ma
    out["atr"] = atr
    out["is_liquidation"] = is_liquidation
    out["liq_low"] = low.where(is_liquidation)
    out["liq_high"] = high.where(is_liquidation)
    return out


def generate_signals(df, vol_len, k_sigma, vol_mult, trend_len, stop_frac):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    ind = indicators(df, vol_len, k_sigma, vol_mult, trend_len, stop_frac)
    is_liquidation = ind["is_liquidation"]
    trend_ma = ind["trend_ma"]
    atr = ind["atr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    high_arr = high.to_numpy()
    liq_arr = is_liquidation.to_numpy()
    trend_arr = trend_ma.to_numpy()
    atr_arr = atr.to_numpy()

    confirm_max = 3   # ventana fija de confirmacion de agotamiento (no es parametro libre: es estructural a la tesis)
    hold_max = 12      # ventana fija de maxima tenencia (no escala posicion, define el cierre temporal de la senal)

    in_position = False
    entry_idx = -1
    liq_low_level = np.nan
    liq_high_level = np.nan
    stop_level = np.nan

    pending_liq_idx = -1  # indice de la ultima barra de liquidacion sin confirmar todavia

    for i in range(n):
        if in_position:
            exit_now = False
            if close_arr[i] > liq_high_level:
                exit_now = True
            elif close_arr[i] < (liq_low_level - stop_frac * atr_arr[entry_idx]):
                exit_now = True
            elif (i - entry_idx) >= hold_max:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_idx = -1
                pending_liq_idx = -1
            continue

        if bool(liq_arr[i]):
            pending_liq_idx = i
            continue

        if pending_liq_idx != -1:
            bars_since = i - pending_liq_idx
            if bars_since > confirm_max:
                pending_liq_idx = -1
            else:
                liq_low = low_arr[pending_liq_idx]
                liq_high = high_arr[pending_liq_idx]
                if low_arr[i] >= liq_low:
                    if close_arr[i] > trend_arr[i] and not np.isnan(trend_arr[i]) and not np.isnan(atr_arr[i]):
                        entries[i] = True
                        in_position = True
                        entry_idx = i
                        liq_low_level = liq_low
                        liq_high_level = liq_high
                    pending_liq_idx = -1
                else:
                    pending_liq_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits