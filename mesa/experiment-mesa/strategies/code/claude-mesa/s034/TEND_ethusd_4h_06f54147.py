import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_shock": (1.2, 3.0, "float"),
    "hold_min": (6, 20, "int"),
    "hold_max": (16, 40, "int"),
}


def indicators(df, k_shock, hold_min, hold_max):
    close = df["close"]
    volume = df["volume"]

    v_corto = volume.rolling(window=6, min_periods=6).mean()
    v_ref = volume.rolling(window=60, min_periods=60).median().shift(6)

    close_shift6 = close.shift(6)

    shock_ratio = v_corto / v_ref
    advance = close - close_shift6

    out = pd.DataFrame(index=df.index)
    out["v_corto"] = v_corto
    out["v_ref"] = v_ref
    out["shock_ratio"] = shock_ratio
    out["close_shift6"] = close_shift6
    out["advance"] = advance
    out["hora"] = df.index.hour
    return out


def generate_signals(df, k_shock, hold_min, hold_max):
    close = df["close"]
    ind = indicators(df, k_shock, hold_min, hold_max)

    shock_ratio = ind["shock_ratio"]
    close_shift6 = ind["close_shift6"]
    hora = ind["hora"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_shock = shock_ratio >= k_shock
    cond_advance = close > close_shift6
    raw_entry_cond = (cond_shock & cond_advance).fillna(False)
    operable = (hora != 0)

    in_position = False
    entry_idx = None
    pending_entry = False

    close_vals = close.values
    close_shift6_vals = close_shift6.values
    raw_cond_vals = raw_entry_cond.values
    operable_vals = operable.values

    i = 0
    while i < n:
        if not in_position:
            if pending_entry:
                if operable_vals[i] and raw_cond_vals[i]:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    pending_entry = False
                elif not operable_vals[i]:
                    # sigue esperando barra operable
                    pass
                else:
                    pending_entry = False
            else:
                if raw_cond_vals[i]:
                    if operable_vals[i]:
                        entries.iloc[i] = True
                        in_position = True
                        entry_idx = i
                    else:
                        pending_entry = True
        else:
            bars_held = i - entry_idx
            if bars_held >= hold_min:
                cs6 = close_shift6_vals[i]
                cv = close_vals[i]
                cond_loss = (not np.isnan(cs6)) and (cv < cs6 * (1 - 0.01))
                cond_timeout = bars_held >= hold_max
                if cond_loss or cond_timeout:
                    if operable_vals[i]:
                        exits.iloc[i] = True
                        in_position = False
                        entry_idx = None
                    # si no operable, se difiere; se revisará en siguientes barras
                    # (la condición de timeout crece, la de loss se re-evalúa)
        i += 1

    return entries, exits