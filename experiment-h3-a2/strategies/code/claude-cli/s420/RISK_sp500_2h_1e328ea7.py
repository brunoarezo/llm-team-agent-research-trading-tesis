import pandas as pd
import numpy as np
import math

# hold_max se fija como constante estructural (no es parámetro libre) para
# respetar el máximo de 5 parámetros declarados. 24 barras de 2h ~ 2 días,
# un tope de seguridad que casi nunca se alcanza porque la salida por
# normalización de ratio (ratio_out) ocurre antes en la gran mayoría de casos.
HOLD_MAX = 24

PARAM_SPACE = {
    "rv_fast": (4, 20, "int"),
    "rv_slow": (40, 200, "int"),
    "ratio_in": (1.1, 2.2, "float"),
    "ratio_out": (0.6, 1.1, "float"),
    "trend_len": (300, 1500, "int"),
}


def indicators(df, rv_fast, rv_slow, ratio_in, ratio_out, trend_len):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    rv_corta = log_ret.rolling(window=rv_fast, min_periods=rv_fast).std()
    rv_larga = log_ret.rolling(window=rv_slow, min_periods=rv_slow).std()

    ratio = rv_corta / rv_larga

    # Retorno acumulado de las últimas rv_fast barras (log-retorno sumado),
    # usando solo barras cerradas hasta t inclusive.
    ret_acum_fast = log_ret.rolling(window=rv_fast, min_periods=rv_fast).sum()

    trend_sma = close.rolling(window=trend_len, min_periods=trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv_corta"] = rv_corta
    out["rv_larga"] = rv_larga
    out["ratio"] = ratio
    out["ret_acum_fast"] = ret_acum_fast
    out["trend_sma"] = trend_sma
    out["close"] = close

    return out


def generate_signals(df, rv_fast, rv_slow, ratio_in, ratio_out, trend_len):
    ind = indicators(df, rv_fast, rv_slow, ratio_in, ratio_out, trend_len)

    ratio = ind["ratio"]
    ret_acum_fast = ind["ret_acum_fast"]
    close = ind["close"]
    trend_sma = ind["trend_sma"]

    valid = ratio.notna() & ret_acum_fast.notna() & trend_sma.notna()

    cond_vol_expansion = ratio >= ratio_in
    cond_caida = ret_acum_fast < 0.0
    cond_regimen = close >= trend_sma

    entries_raw = valid & cond_vol_expansion & cond_caida & cond_regimen
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    ratio_vals = ratio.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            r = ratio_vals[i]
            cond_salida_ratio = (not math.isnan(r)) and (r <= ratio_out)
            cond_salida_tiempo = bars_in_trade >= HOLD_MAX
            if cond_salida_ratio or cond_salida_tiempo:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits