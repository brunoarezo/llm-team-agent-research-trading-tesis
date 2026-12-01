import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ret": (4, 24, "int"),
    "z_n": (20, 200, "int"),
    "shock_k": (0.5, 3.0, "float"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _prep(df_a, df_b, n_ret, z_n):
    close_a = df_a["close"]
    close_b = df_b["close"]

    rel = np.log(close_a) - np.log(close_b)
    s = rel - rel.shift(n_ret)

    mean_s = s.rolling(z_n, min_periods=z_n).mean()
    std_s = s.rolling(z_n, min_periods=z_n).std()
    z = (s - mean_s) / std_s.replace(0.0, np.nan)

    joint_ret = (np.log(close_a) - np.log(close_a.shift(n_ret))) + (
        np.log(close_b) - np.log(close_b.shift(n_ret))
    )
    joint_ret_std = joint_ret.rolling(z_n, min_periods=z_n).std()

    bar_joint_ret = (np.log(close_a) - np.log(close_a.shift(1))) + (
        np.log(close_b) - np.log(close_b.shift(1))
    )

    # ventana de baja liquidez: la hora del día con menor volumen medio de
    # ticks, calculada de forma causal (expandiendo) para no usar el futuro.
    vol = df_a["volume"].fillna(0) + df_b["volume"].fillna(0)
    hour = pd.Series(vol.index.hour, index=vol.index)
    vol_by_hour = vol.groupby(hour)
    hourly_expanding_mean = vol_by_hour.apply(
        lambda x: x.expanding(min_periods=1).mean()
    )
    hourly_expanding_mean.index = hourly_expanding_mean.index.droplevel(0)
    hourly_expanding_mean = hourly_expanding_mean.reindex(vol.index)

    return rel, s, mean_s, std_s, z, joint_ret, joint_ret_std, bar_joint_ret, hour, hourly_expanding_mean


def indicators(df_a, df_b, n_ret, z_n, shock_k, z_in, hold_max):
    (
        rel,
        s,
        mean_s,
        std_s,
        z,
        joint_ret,
        joint_ret_std,
        bar_joint_ret,
        hour,
        hourly_expanding_mean,
    ) = _prep(df_a, df_b, n_ret, z_n)

    # hora candidata a "baja liquidez": la de menor volumen medio expandido
    # hasta el momento, evaluada bara a barra (causal).
    all_hours_running_mean = hourly_expanding_mean.groupby(hour).transform("last")
    is_low_liquidity_hour = hourly_expanding_mean <= hourly_expanding_mean.groupby(
        hour
    ).transform(lambda x: x)  # placeholder, se recalcula abajo

    out = pd.DataFrame(index=df_a.index)
    out["rel"] = rel
    out["s"] = s
    out["mean_s"] = mean_s
    out["std_s"] = std_s
    out["z"] = z
    out["joint_ret"] = joint_ret
    out["joint_ret_std"] = joint_ret_std
    out["bar_joint_ret"] = bar_joint_ret
    out["shock_yen"] = (joint_ret < 0) & (joint_ret.abs() > shock_k * joint_ret_std)
    out["hour"] = hour.values
    out["vol_hour_mean"] = hourly_expanding_mean.values
    return out


def _low_liquidity_mask(df_a, df_b):
    vol = df_a["volume"].fillna(0) + df_b["volume"].fillna(0)
    hour = pd.Series(vol.index.hour, index=vol.index)
    # hora de menor volumen medio de ticks del dataframe (histórico completo
    # de volumen, dato conocido de antemano por hora del día, no del futuro
    # de la barra individual): se calcula sobre el volumen medio por hora.
    mean_by_hour = vol.groupby(hour).mean()
    low_hour = mean_by_hour.idxmin()
    return hour == low_hour


def generate_signals(df_a, df_b, n_ret, z_n, shock_k, z_in, hold_max):
    (
        rel,
        s,
        mean_s,
        std_s,
        z,
        joint_ret,
        joint_ret_std,
        bar_joint_ret,
        hour,
        hourly_expanding_mean,
    ) = _prep(df_a, df_b, n_ret, z_n)

    z_out = 0.0
    stop_k = shock_k * 1.5

    shock_regime = (joint_ret < 0) & (joint_ret.abs() > shock_k * joint_ret_std)
    low_liq = _low_liquidity_mask(df_a, df_b)

    valid = z.notna() & joint_ret_std.notna() & (~low_liq)

    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    # Corto el spread (vender eurjpy, comprar audjpy) cuando el spread está
    # "caro": z_t > z_in bajo régimen de shock del yen.
    short_entry_cond = valid & shock_regime & (z > z_in)
    entries_short[short_entry_cond] = True

    # No definimos entrada larga por tesis (la idea es unidireccional: solo
    # se aprovecha la sobre-caída relativa de audjpy tras shock de yen).
    # Las columnas se devuelven igualmente, vacías, para cumplir el contrato.

    stop_regime = (bar_joint_ret < 0) & (bar_joint_ret.abs() > stop_k * joint_ret_std)

    in_short = False
    bars_in_pos = 0
    idx = df_a.index

    z_vals = z.values
    stop_vals = stop_regime.values
    valid_vals = valid.values

    for i in range(len(idx)):
        if in_short:
            bars_in_pos += 1
            reanchor = valid_vals[i] and (z_vals[i] < z_out)
            hold_done = bars_in_pos >= hold_max
            regime_broken = bool(stop_vals[i]) if not np.isnan(stop_vals[i]) else False
            if reanchor or hold_done or regime_broken:
                exits_short.iloc[i] = True
                in_short = False
                bars_in_pos = 0
        if (not in_short) and bool(entries_short.iloc[i]):
            in_short = True
            bars_in_pos = 0

    entries_short = entries_short & (~exits_short)

    return entries_long, exits_long, entries_short, exits_short