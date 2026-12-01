import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (10, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "lead_mult": (1.2, 5.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, z_len, z_in, z_out, lead_mult, hold_max):
    # df_a = ndx, df_b = sp500
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(z_len).mean()
    spread_std = spread.rolling(z_len).std()
    z = (spread - spread_mean) / spread_std

    ret_ndx = close_a.pct_change()
    ret_sp500 = close_b.pct_change()

    ndx_leads = ret_ndx.abs() > (lead_mult * ret_sp500.abs())

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "z": z,
            "ret_ndx": ret_ndx,
            "ret_sp500": ret_sp500,
            "ndx_leads": ndx_leads,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_len, z_in, z_out, lead_mult, hold_max):
    ind = indicators(df_a, df_b, z_len, z_in, z_out, lead_mult, hold_max)

    z = ind["z"]
    ndx_leads = ind["ndx_leads"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    cheap = (z < -z_in) & ndx_leads
    expensive = (z > z_in) & ndx_leads
    close_cond = z.abs() < z_out

    valid = z.notna() & ndx_leads.notna()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        if not bool(valid.iloc[i]):
            continue

        if position == 0:
            if bool(cheap.iloc[i]):
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif bool(expensive.iloc[i]):
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if bool(close_cond.iloc[i]) or bars_held >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if bool(close_cond.iloc[i]) or bars_held >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short