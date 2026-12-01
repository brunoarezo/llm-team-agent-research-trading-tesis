import pandas as pd


PARAM_SPACE = {
    "k": (2, 20, "int"),
    "disloc_pct": (0.001, 0.02, "float"),
    "move_min": (0.0005, 0.015, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, k, disloc_pct, move_min, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    ret_a_k = close_a.pct_change(k)
    ret_b_k = close_b.pct_change(k)
    diff_k = ret_a_k - ret_b_k

    out = pd.DataFrame(
        {
            "ret_a_k": ret_a_k,
            "ret_b_k": ret_b_k,
            "diff_k": diff_k,
            "abs_ret_a_k": ret_a_k.abs(),
            "abs_ret_b_k": ret_b_k.abs(),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, k, disloc_pct, move_min, hold_max):
    ind = indicators(df_a, df_b, k, disloc_pct, move_min, hold_max)
    diff_k = ind["diff_k"]
    abs_ret_a_k = ind["abs_ret_a_k"]
    abs_ret_b_k = ind["abs_ret_b_k"]

    idx = diff_k.index
    n = len(idx)

    # Barato: xbrusd se quedó rezagado frente a un movimiento propio de xtiusd
    # -> largo el spread (comprar xbrusd, vender xtiusd).
    raw_long_entry = (diff_k < -disloc_pct) & (abs_ret_b_k > move_min)
    # Caro: xbrusd se movió por su cuenta y xtiusd no lo siguió
    # -> corto el spread (vender xbrusd, comprar xtiusd).
    raw_short_entry = (diff_k > disloc_pct) & (abs_ret_a_k > move_min)
    # Blindaje de exclusividad (los signos ya son mutuamente excluyentes).
    raw_short_entry = raw_short_entry & ~raw_long_entry

    exit_band = disloc_pct / 2.0
    close_band = diff_k.abs() <= exit_band

    valid = diff_k.notna() & abs_ret_a_k.notna() & abs_ret_b_k.notna()

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        if not valid.iloc[i]:
            continue

        if position == 0:
            if raw_long_entry.iloc[i]:
                long_entries.iloc[i] = True
                position = 1
                bars_held = 0
            elif raw_short_entry.iloc[i]:
                short_entries.iloc[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            do_exit = bool(close_band.iloc[i]) or bars_held >= hold_max
            if do_exit:
                if position == 1:
                    long_exits.iloc[i] = True
                else:
                    short_exits.iloc[i] = True
                position = 0
                bars_held = 0

    return long_entries, long_exits, short_entries, short_exits