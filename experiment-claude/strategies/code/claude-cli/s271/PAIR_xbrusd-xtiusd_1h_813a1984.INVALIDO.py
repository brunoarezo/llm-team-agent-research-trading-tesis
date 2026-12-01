import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k_shock": (1.0, 4.0, "float"),
    "k_quiet": (0.3, 2.0, "float"),
    "hold_max": (3, 48, "int"),
}


def _normalized_returns(df, vol_n):
    log_ret = np.log(df["close"]).diff()
    vol = log_ret.rolling(vol_n, min_periods=vol_n).std()
    r_norm = log_ret / vol
    return log_ret, vol, r_norm


def indicators(df_a, df_b, vol_n, k_shock, k_quiet, hold_max):
    idx = df_a.index.union(df_b.index)
    df_a = df_a.reindex(idx)
    df_b = df_b.reindex(idx)

    log_ret_a, vol_a, r_a = _normalized_returns(df_a, vol_n)
    log_ret_b, vol_b, r_b = _normalized_returns(df_b, vol_n)

    ny_hour = idx.hour
    in_ny_close = (ny_hour >= 17) & (ny_hour <= 21)
    in_ny_close = pd.Series(in_ny_close, index=idx)

    out = pd.DataFrame(index=idx)
    out["log_ret_a"] = log_ret_a
    out["log_ret_b"] = log_ret_b
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["in_ny_close"] = in_ny_close
    out["dislocation"] = r_a - r_b
    return out


def generate_signals(df_a, df_b, vol_n, k_shock, k_quiet, hold_max):
    ind = indicators(df_a, df_b, vol_n, k_shock, k_quiet, hold_max)
    idx = ind.index

    r_a = ind["r_a"]
    r_b = ind["r_b"]
    in_ny_close = ind["in_ny_close"]

    valid = r_a.notna() & r_b.notna()

    # Spread barato: pata A (brent) se desploma fuerte, pata B (wti) se queda quieta
    raw_long = valid & in_ny_close & (r_a < -k_shock) & (r_b.abs() < k_quiet)
    # Spread caro: pata A (brent) sube fuerte, pata B (wti) se queda quieta
    raw_short = valid & in_ny_close & (r_a > k_shock) & (r_b.abs() < k_quiet)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    cum_dislocation = 0.0

    raw_long_arr = raw_long.to_numpy()
    raw_short_arr = raw_short.to_numpy()
    r_a_arr = r_a.to_numpy()
    r_b_arr = r_b.to_numpy()
    valid_arr = valid.to_numpy()

    for i in range(n):
        if position == 0:
            long_sig = bool(raw_long_arr[i])
            short_sig = bool(raw_short_arr[i])
            if long_sig and not short_sig:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_pos = 0
                cum_dislocation = 0.0
            elif short_sig and not long_sig:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_pos = 0
                cum_dislocation = 0.0
        else:
            bars_in_pos += 1
            if valid_arr[i]:
                cum_dislocation += (r_a_arr[i] - r_b_arr[i])

            exit_now = False
            if bars_in_pos >= hold_max:
                exit_now = True
            elif position == 1 and cum_dislocation >= 0:
                exit_now = True
            elif position == -1 and cum_dislocation <= 0:
                exit_now = True

            if exit_now:
                if position == 1:
                    salidas_largo.iat[i] = True
                else:
                    salidas_corto.iat[i] = True
                position = 0
                bars_in_pos = 0
                cum_dislocation = 0.0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto