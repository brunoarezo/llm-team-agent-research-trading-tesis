import pandas as pd
import numpy as np

PARAM_SPACE = {
    "disp_n": (20, 200, "int"),
    "k": (1.0, 4.0, "float"),
    "min_move": (0.2, 2.0, "float"),
    "rev_frac": (0.2, 0.9, "float"),
    "hold_max": (2, 12, "int"),
}


def indicators(df_a, df_b, disp_n, k, min_move, rev_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    # d = retorno_ndx - retorno_sp500  -> df_b es ndx, df_a es sp500 (ver generate_signals)
    d = ret_b - ret_a

    sigma_d = d.rolling(disp_n, min_periods=disp_n).std()

    z = d / sigma_d

    abs_move = (ret_a.abs() + ret_b.abs())
    move_ratio = abs_move / sigma_d

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["sigma_d"] = sigma_d
    out["z"] = z
    out["move_ratio"] = move_ratio
    return out


def generate_signals(df_a, df_b, disp_n, k, min_move, rev_frac, hold_max):
    ind = indicators(df_a, df_b, disp_n, k, min_move, rev_frac, hold_max)
    idx = df_a.index
    n = len(idx)

    d = ind["d"]
    z = ind["z"]
    move_ratio = ind["move_ratio"]

    valid = z.notna() & move_ratio.notna()

    # Dislocación: ndx (b) se ha movido por encima de sp500 (a) en una sola barra
    # => spread caro (comprar ndx=b rezagado no, aquí b se disparó): comprar el rezagado (a) = largo spread
    # z > k  -> d = ret_b - ret_a grande y positivo -> b subió mucho más que a -> a es el rezagado
    #           -> comprar a, vender b -> LARGO spread
    # z < -k -> a subió mucho más que b -> b es el rezagado
    #           -> comprar b, vender a -> CORTO spread
    raw_long_entry = valid & (z > k) & (move_ratio > min_move)
    raw_short_entry = valid & (z < -k) & (move_ratio > min_move)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    d_vals = d.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0
    entry_d_cum = 0.0  # dislocacion inicial (acumulada) a revertir
    d_cum_since_entry = 0.0

    for i in range(n):
        di = d_vals[i]
        if np.isnan(di):
            di_safe = 0.0
        else:
            di_safe = di

        if position == 0:
            if raw_long_vals[i]:
                position = 1
                bars_in_pos = 0
                entry_d_cum = di_safe  # dislocacion inicial: d de la barra que dispara (positivo)
                d_cum_since_entry = 0.0
                entries_long.iloc[i] = True
            elif raw_short_vals[i]:
                position = -1
                bars_in_pos = 0
                entry_d_cum = di_safe  # negativo
                d_cum_since_entry = 0.0
                entries_short.iloc[i] = True
        else:
            bars_in_pos += 1
            d_cum_since_entry += di_safe

            do_exit = False
            if bars_in_pos >= hold_max:
                do_exit = True
            else:
                if position == 1 and entry_d_cum > 0:
                    # reversion: d_cum_since_entry negativo compensa la dislocacion positiva inicial
                    reverted = -d_cum_since_entry
                    if reverted >= rev_frac * entry_d_cum:
                        do_exit = True
                elif position == -1 and entry_d_cum < 0:
                    reverted = -d_cum_since_entry
                    if reverted <= rev_frac * entry_d_cum:
                        do_exit = True

            if do_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0
                entry_d_cum = 0.0
                d_cum_since_entry = 0.0

    return entries_long, exits_long, entries_short, exits_short