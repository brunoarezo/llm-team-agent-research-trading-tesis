import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_n": (3, 8, "int"),
    "drop_k": (1.0, 2.5, "float"),
    "vol_jump": (1.2, 2.5, "float"),
    "trend_ma": (100, 400, "int"),
    "exit_ma": (10, 30, "int"),
}

MAX_HOLD = 20
INTRABAR_FRACTION = 0.25


def indicators(df, drop_n, drop_k, vol_jump, trend_ma, exit_ma):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    ret1 = close.pct_change()

    # Retorno acumulado de las ultimas drop_n barras
    cum_ret_n = close.pct_change(periods=drop_n)

    # Desviacion tipica de los retornos de drop_n barras, medida sobre 250 obs
    roll_cum_ret_n = cum_ret_n.rolling(250, min_periods=50)
    cum_ret_n_std_250 = roll_cum_ret_n.std()

    # Volatilidad realizada corta: desviacion tipica de retornos de 1 barra
    # sobre las ultimas drop_n barras
    vol_short = ret1.rolling(drop_n, min_periods=drop_n).std()

    # Volatilidad de referencia: misma medida sobre las 100 barras previas
    # (excluyendo la ventana corta actual, usando solo datos pasados)
    vol_ref = ret1.rolling(100, min_periods=30).std().shift(drop_n)

    vol_ratio = vol_short / vol_ref

    trend_sma = close.rolling(trend_ma, min_periods=trend_ma // 2).mean()
    exit_sma = close.rolling(exit_ma, min_periods=exit_ma // 2).mean()

    bar_range = (high - low)
    intrabar_floor = low + INTRABAR_FRACTION * bar_range

    low_n_prev = low.shift(1).rolling(drop_n, min_periods=drop_n).min()

    out = pd.DataFrame(index=df.index)
    out["cum_ret_n"] = cum_ret_n
    out["cum_ret_n_std_250"] = cum_ret_n_std_250
    out["vol_short"] = vol_short
    out["vol_ref"] = vol_ref
    out["vol_ratio"] = vol_ratio
    out["trend_sma"] = trend_sma
    out["exit_sma"] = exit_sma
    out["close_vs_intrabar_floor"] = close - intrabar_floor
    out["low_n_prev"] = low_n_prev
    return out


def generate_signals(df, drop_n, drop_k, vol_jump, trend_ma, exit_ma):
    close = df["close"]
    ind = indicators(df, drop_n, drop_k, vol_jump, trend_ma, exit_ma)

    cond_drop = ind["cum_ret_n"] < -drop_k * ind["cum_ret_n_std_250"]
    cond_vol_jump = ind["vol_ratio"] >= vol_jump
    cond_trend = close > ind["trend_sma"]
    cond_intrabar = ind["close_vs_intrabar_floor"] > 0

    valid = (
        ind["cum_ret_n_std_250"].notna()
        & ind["vol_ref"].notna()
        & ind["trend_sma"].notna()
        & ind["low_n_prev"].notna()
    )

    entries_raw = cond_drop & cond_vol_jump & cond_trend & cond_intrabar & valid
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    close_vals = close.values
    exit_sma_vals = ind["exit_sma"].values
    vol_short_vals = ind["vol_short"].values
    vol_ref_vals = ind["vol_ref"].values
    low_n_prev_vals = ind["low_n_prev"].values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                stop_level = low_n_prev_vals[i]
        else:
            held = i - entry_idx
            exit_signal = False

            if not math.isnan(exit_sma_vals[i]) and close_vals[i] >= exit_sma_vals[i]:
                exit_signal = True

            if (
                not math.isnan(vol_short_vals[i])
                and not math.isnan(vol_ref_vals[i])
                and vol_ref_vals[i] > 0
                and vol_short_vals[i] < vol_ref_vals[i]
            ):
                exit_signal = True

            if held >= MAX_HOLD:
                exit_signal = True

            if not math.isnan(stop_level) and close_vals[i] < stop_level:
                exit_signal = True

            if exit_signal:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                stop_level = np.nan

    return entries, exits