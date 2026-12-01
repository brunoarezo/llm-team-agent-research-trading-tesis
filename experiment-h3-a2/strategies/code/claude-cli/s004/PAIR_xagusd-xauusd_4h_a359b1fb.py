import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_window": (10, 80, "int"),
    "vol_window": (10, 80, "int"),
    "shock_k": (1.0, 3.5, "float"),
    "vol_z": (1.0, 3.5, "float"),
    "max_bars": (3, 30, "int"),
}


def indicators(df_a, df_b, ret_window, vol_window, shock_k, vol_z, max_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a).diff()
    log_ret_b = np.log(close_b).diff()

    rel_ret = log_ret_b - log_ret_a  # plata (b) menos oro (a)
    rel_ret_std = rel_ret.rolling(ret_window, min_periods=ret_window).std()
    rel_ret_z = rel_ret / rel_ret_std.replace(0.0, np.nan)

    vol_b = df_b["volume"]
    vol_mean = vol_b.rolling(vol_window, min_periods=vol_window).mean()
    vol_std = vol_b.rolling(vol_window, min_periods=vol_window).std()
    vol_zscore = (vol_b - vol_mean) / vol_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ret_a"] = log_ret_a
    out["log_ret_b"] = log_ret_b
    out["rel_ret"] = rel_ret
    out["rel_ret_std"] = rel_ret_std
    out["rel_ret_z"] = rel_ret_z
    out["vol_b"] = vol_b
    out["vol_mean"] = vol_mean
    out["vol_std"] = vol_std
    out["vol_zscore"] = vol_zscore
    out["cheap_signal"] = (rel_ret < -shock_k * rel_ret_std) & (vol_zscore > vol_z)
    out["expensive_signal"] = (rel_ret > shock_k * rel_ret_std) & (vol_zscore > vol_z)

    return out


def generate_signals(df_a, df_b, ret_window, vol_window, shock_k, vol_z, max_bars):
    ind = indicators(df_a, df_b, ret_window, vol_window, shock_k, vol_z, max_bars)
    rel_ret = ind["rel_ret"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)   # largo spread: largo plata / corto oro
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)  # corto spread: corto plata / largo oro
    exits_short = pd.Series(False, index=idx)

    cheap_arr = ind["cheap_signal"].to_numpy()
    expensive_arr = ind["expensive_signal"].to_numpy()
    rel_ret_arr = rel_ret.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0
    cum_rel_ret = 0.0
    prev_cum_sign = 0  # signo del retorno relativo acumulado justo tras la entrada

    for i in range(n):
        if not np.isfinite(rel_ret_arr[i]):
            continue

        if position == 0:
            can_enter = True  # no hay solapamiento posible con exclusividad garantizada abajo
            if can_enter and cheap_arr[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
                cum_rel_ret = 0.0
                prev_cum_sign = 0
            elif can_enter and expensive_arr[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
                cum_rel_ret = 0.0
                prev_cum_sign = 0
        else:
            bars_in_trade += 1
            prev_cum = cum_rel_ret
            cum_rel_ret += rel_ret_arr[i]

            do_exit = False
            # cruce por cero o cambio de signo del retorno relativo acumulado desde la entrada
            if prev_cum == 0.0:
                if cum_rel_ret != 0.0 and bars_in_trade > 1:
                    # ya se movio desde cero sin volver; nada especial aqui
                    pass
            else:
                if (cum_rel_ret == 0.0) or (np.sign(cum_rel_ret) != np.sign(prev_cum)):
                    do_exit = True
            if cum_rel_ret == 0.0 and bars_in_trade >= 1 and prev_cum != 0.0:
                do_exit = True

            if bars_in_trade >= max_bars:
                do_exit = True

            if do_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0
                cum_rel_ret = 0.0

    return entries_long, exits_long, entries_short, exits_short