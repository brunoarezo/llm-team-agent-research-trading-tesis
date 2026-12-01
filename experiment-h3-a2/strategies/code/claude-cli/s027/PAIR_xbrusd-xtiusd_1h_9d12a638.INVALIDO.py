import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "r": (1.2, 4.0, "float"),
    "d": (1.0, 4.0, "float"),
    "hold_bars": (4, 60, "int"),
}


def indicators(df_a, df_b, ventana, r, d, hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    mean_vol_a = vol_a.rolling(ventana).mean()
    mean_vol_b = vol_b.rolling(ventana).mean()

    act_a = vol_a / mean_vol_a
    act_b = vol_b / mean_vol_b

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()
    rel_ret = ret_a - ret_b

    # desviación típica del retorno relativo calculada SOLO con barras pasadas
    # (shift(1) antes del rolling) para no contaminar el umbral con la propia
    # barra que estamos evaluando y no usar información futura.
    rel_ret_std = rel_ret.shift(1).rolling(ventana).std()

    divergence_a = (act_a > r) & (act_b < 1.0)
    divergence_b = (act_b > r) & (act_a < 1.0)
    divergence = divergence_a | divergence_b

    big_move = rel_ret.abs() > (d * rel_ret_std)

    out = pd.DataFrame(index=df_a.index)
    out["act_a"] = act_a
    out["act_b"] = act_b
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["rel_ret"] = rel_ret
    out["rel_ret_std"] = rel_ret_std
    out["divergence_a"] = divergence_a
    out["divergence_b"] = divergence_b
    out["divergence"] = divergence
    out["big_move"] = big_move
    out["signal_raw"] = divergence & big_move
    return out


def generate_signals(df_a, df_b, ventana, r, d, hold_bars):
    ind = indicators(df_a, df_b, ventana, r, d, hold_bars)
    idx = df_a.index
    n = len(idx)

    rel_ret = ind["rel_ret"]
    rel_ret_std = ind["rel_ret_std"]
    signal_raw = ind["signal_raw"]

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1
    initial_dev = 0.0
    cum_since_entry = 0.0

    for i in range(n):
        r_ret = rel_ret.iloc[i]
        std_i = rel_ret_std.iloc[i]
        sig = signal_raw.iloc[i]
        valid = pd.notna(r_ret) and pd.notna(std_i) and std_i > 0

        if position == 0:
            if valid and sig:
                if r_ret < 0:
                    # el brent quedó rezagado (idiosincrásico): spread barato -> largo
                    entries_long.iloc[i] = True
                    position = 1
                    entry_bar = i
                    initial_dev = r_ret
                    cum_since_entry = 0.0
                elif r_ret > 0:
                    # el brent se adelantó (idiosincrásico): spread caro -> corto
                    entries_short.iloc[i] = True
                    position = -1
                    entry_bar = i
                    initial_dev = r_ret
                    cum_since_entry = 0.0
        else:
            if pd.notna(r_ret):
                cum_since_entry += r_ret

            bars_held = i - entry_bar
            target = 0.5 * abs(initial_dev)

            if position == 1:
                reverted = cum_since_entry >= target
            else:
                reverted = cum_since_entry <= -target

            timed_out = bars_held >= hold_bars

            if reverted or timed_out:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                entry_bar = -1
                initial_dev = 0.0
                cum_since_entry = 0.0

    return entries_long, exits_long, entries_short, exits_short