import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "imp_n": (3, 20, "int"),
    "std_n": (20, 120, "int"),
    "k": (1.0, 3.0, "float"),
    "uni_ratio": (1.2, 4.0, "float"),
    "rev_frac": (0.2, 0.8, "float"),
}


def _log_ret_cum(close, imp_n):
    log_close = np.log(close)
    return log_close - log_close.shift(imp_n)


def indicators(df_a, df_b, imp_n, std_n, k, uni_ratio, rev_frac):
    # df_a = xauusd (oro), df_b = xagusd (plata)
    rA = _log_ret_cum(df_a["close"], imp_n)
    rG = _log_ret_cum(df_b["close"], imp_n)

    d = rG - rA
    sigma_d = d.rolling(std_n).std()

    abs_rA = rA.abs()
    abs_rG = rG.abs()
    # evita división por cero: unilateralidad medida por comparación directa
    unilateral = abs_rG >= (uni_ratio * abs_rA)

    upper_entry = k * sigma_d
    lower_entry = -k * sigma_d
    upper_exit = k * (1 - rev_frac) * sigma_d
    lower_exit = -k * (1 - rev_frac) * sigma_d

    out = pd.DataFrame(index=df_a.index)
    out["rA"] = rA
    out["rG"] = rG
    out["d"] = d
    out["sigma_d"] = sigma_d
    out["unilateral"] = unilateral
    out["upper_entry"] = upper_entry
    out["lower_entry"] = lower_entry
    out["upper_exit"] = upper_exit
    out["lower_exit"] = lower_exit
    return out


def generate_signals(df_a, df_b, imp_n, std_n, k, uni_ratio, rev_frac):
    ind = indicators(df_a, df_b, imp_n, std_n, k, uni_ratio, rev_frac)

    d = ind["d"]
    sigma_d = ind["sigma_d"]
    unilateral = ind["unilateral"]
    lower_entry = ind["lower_entry"]
    upper_entry = ind["upper_entry"]
    lower_exit = ind["lower_exit"]
    upper_exit = ind["upper_exit"]

    valid = sigma_d.notna() & d.notna()

    # SPREAD BARATO -> largo spread (largo xagusd / corto xauusd)
    long_entry_raw = valid & unilateral & (d <= lower_entry)

    # SPREAD CARO -> corto spread (largo xauusd / corto xagusd)
    short_entry_raw = valid & unilateral & (d >= upper_entry)

    # Exclusividad estricta en caso de empate teorico (no deberia ocurrir
    # simultaneamente por signos opuestos, pero se fuerza por seguridad)
    long_entry = long_entry_raw & ~short_entry_raw
    short_entry = short_entry_raw & ~long_entry_raw

    # Condiciones de salida por reversion de d
    long_exit_cond = valid & (d >= lower_exit)
    short_exit_cond = valid & (d <= upper_exit)

    n = len(d)
    long_exits = pd.Series(False, index=d.index)
    short_exits = pd.Series(False, index=d.index)

    in_long = False
    in_short = False
    bars_in_pos = 0
    hold_max = std_n  # ligado a la ventana de referencia del residuo

    long_entry_out = pd.Series(False, index=d.index)
    short_entry_out = pd.Series(False, index=d.index)

    le_arr = long_entry.values
    se_arr = short_entry.values
    lec_arr = long_exit_cond.values
    sec_arr = short_exit_cond.values

    le_out = np.zeros(n, dtype=bool)
    se_out = np.zeros(n, dtype=bool)
    lx_out = np.zeros(n, dtype=bool)
    sx_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_long:
            bars_in_pos += 1
            if lec_arr[i] or bars_in_pos >= hold_max:
                lx_out[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            if sec_arr[i] or bars_in_pos >= hold_max:
                sx_out[i] = True
                in_short = False
                bars_in_pos = 0

        if not in_long and not in_short:
            if le_arr[i]:
                le_out[i] = True
                in_long = True
                bars_in_pos = 0
            elif se_arr[i]:
                se_out[i] = True
                in_short = True
                bars_in_pos = 0

    entradas_largo = pd.Series(le_out, index=d.index)
    salidas_largo = pd.Series(lx_out, index=d.index)
    entradas_corto = pd.Series(se_out, index=d.index)
    salidas_corto = pd.Series(sx_out, index=d.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto