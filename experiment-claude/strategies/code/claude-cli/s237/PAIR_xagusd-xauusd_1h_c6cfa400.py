import pandas as pd
import numpy as np


PARAM_SPACE = {
    "beta_n": (20, 150, "int"),
    "vol_n": (20, 150, "int"),
    "lag_mult": (0.5, 3.5, "float"),
    "stop_mult": (2.0, 6.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df_a, df_b, beta_n, vol_n, lag_mult, stop_mult, hold_bars):
    # df_a = xagusd (plata, rezagada), df_b = xauusd (oro, líder)
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    vol_a = ret_a.rolling(beta_n, min_periods=beta_n).std()
    vol_b = ret_b.rolling(beta_n, min_periods=beta_n).std()
    vol_b_safe = vol_b.where(vol_b > 0)

    beta = vol_a / vol_b_safe

    mismatch = ret_a - beta * ret_b
    mismatch = mismatch.replace([np.inf, -np.inf], np.nan)

    mismatch_std = mismatch.rolling(vol_n, min_periods=vol_n).std()
    z = mismatch / mismatch_std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "beta": beta,
            "mismatch": mismatch,
            "mismatch_std": mismatch_std,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, beta_n, vol_n, lag_mult, stop_mult, hold_bars):
    ind = indicators(df_a, df_b, beta_n, vol_n, lag_mult, stop_mult, hold_bars)

    mismatch = ind["mismatch"]
    mismatch_std = ind["mismatch_std"]
    ret_b = ind["ret_b"]

    n = len(ind)
    entries_long = pd.Series(False, index=ind.index)
    exits_long = pd.Series(False, index=ind.index)
    entries_short = pd.Series(False, index=ind.index)
    exits_short = pd.Series(False, index=ind.index)

    valid = mismatch.notna() & mismatch_std.notna() & (mismatch_std > 0) & ret_b.notna()

    position = 0        # 0 = flat, 1 = largo spread (largo A/xagusd, corto B/xauusd), -1 = corto spread
    bars_in_trade = 0
    cum_mismatch = 0.0

    mismatch_v = mismatch.values
    mismatch_std_v = mismatch_std.values
    ret_b_v = ret_b.values
    valid_v = valid.values

    for i in range(n):
        if not valid_v[i]:
            continue

        m = mismatch_v[i]
        s = mismatch_std_v[i]
        rb = ret_b_v[i]

        if position != 0:
            bars_in_trade += 1
            cum_mismatch += m

            exit_now = False
            # cierre forzado: el desajuste se amplía más allá de stop_mult desviaciones
            if abs(m) > stop_mult * s:
                exit_now = True
            # cierre anticipado: el desajuste acumulado desde la entrada vuelve a cero
            if position == 1 and cum_mismatch >= 0:
                exit_now = True
            if position == -1 and cum_mismatch <= 0:
                exit_now = True
            # cierre por tiempo
            if bars_in_trade >= hold_bars:
                exit_now = True

            if exit_now:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0
                cum_mismatch = 0.0
            continue

        # posición plana: evaluar entradas
        long_cond = (m < -lag_mult * s) and (rb > 0)
        short_cond = (m > lag_mult * s) and (rb < 0)

        if long_cond and not short_cond:
            entries_long.iloc[i] = True
            position = 1
            bars_in_trade = 0
            cum_mismatch = 0.0
        elif short_cond and not long_cond:
            entries_short.iloc[i] = True
            position = -1
            bars_in_trade = 0
            cum_mismatch = 0.0

    return entries_long, exits_long, entries_short, exits_short