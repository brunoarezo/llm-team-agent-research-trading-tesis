import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (5, 60, "int"),
    "z_window": (30, 300, "int"),
    "z_in": (0.5, 3.0, "float"),
    "z_out": (0.0, 0.75, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, atr_window, z_window, z_in, z_out, max_hold):
    # df_a = xbrusd (Brent), df_b = xtiusd (WTI)
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    tr_a = (a["high"] - a["low"]) / a["close"]
    tr_b = (b["high"] - b["low"]) / b["close"]

    atr_a = tr_a.rolling(atr_window, min_periods=atr_window).mean()
    atr_b = tr_b.rolling(atr_window, min_periods=atr_window).mean()

    # r = rango realizado del WTI / rango realizado del Brent
    r = atr_b / atr_a

    r_mean = r.rolling(z_window, min_periods=z_window).mean()
    r_std = r.rolling(z_window, min_periods=z_window).std()

    z = (r - r_mean) / r_std

    out = pd.DataFrame(
        {
            "tr_a": tr_a,
            "tr_b": tr_b,
            "atr_a": atr_a,
            "atr_b": atr_b,
            "r": r,
            "r_mean": r_mean,
            "r_std": r_std,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, atr_window, z_window, z_in, z_out, max_hold):
    ind = indicators(df_a, df_b, atr_window, z_window, z_in, z_out, max_hold)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values

    position = 0  # 0 = plano, 1 = largo el spread (largo A / corto B), -1 = corto el spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            # z_r alto -> WTI con rango inflado respecto a Brent -> spread BARATO
            # comprar xbrusd (A), vender xtiusd (B) => largo el spread
            if zi > z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            # z_r bajo -> spread CARO -> pata inversa
            elif zi < -z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            if position == 1:
                if abs(zi) < z_out or bars_held >= max_hold:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                if abs(zi) < z_out or bars_held >= max_hold:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_held = 0

    return entries_long, exits_long, entries_short, exits_short