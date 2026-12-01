import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "eff_thr": (0.25, 0.6, "float"),
    "hold_bars": (6, 30, "int"),
}


def _broker_hour(df):
    return df.index.hour


def indicators(df, n, eff_thr, hold_bars):
    close = df["close"]

    neto = close - close.shift(n)
    diffs_abs = close.diff().abs()
    camino = diffs_abs.rolling(window=n, min_periods=n).sum()
    dmax = diffs_abs.rolling(window=n, min_periods=n).max()

    eff = neto / camino.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["neto"] = neto
    out["camino"] = camino
    out["dmax"] = dmax
    out["eff"] = eff
    out["hour"] = _broker_hour(df)
    return out


def generate_signals(df, n, eff_thr, hold_bars):
    ind = indicators(df, n, eff_thr, hold_bars)

    neto = ind["neto"]
    camino = ind["camino"]
    dmax = ind["dmax"]
    eff = ind["eff"]
    hour = ind["hour"]

    hold_bars_capped = min(hold_bars, 30)

    eligible_hour = hour.isin([12, 16, 20])

    cond_neto_pos = neto > 0
    cond_camino_pos = camino > 0
    cond_eff = eff >= eff_thr
    cond_dmax = dmax <= 0.6 * neto

    entry_signal = (
        eligible_hour
        & cond_neto_pos
        & cond_camino_pos
        & cond_eff
        & cond_dmax
    ).fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_hour0 = (hour == 0)

    in_position = False
    entry_idx = -1

    entry_positions = np.flatnonzero(entry_signal.to_numpy())
    entry_set = set(entry_positions.tolist())

    i = 0
    while i < n_bars:
        if not in_position:
            if i in entry_set:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
        else:
            # evaluate exit starting from the bar after entry
            bars_held = i - entry_idx
            exit_now = False

            if bars_held >= 1:
                # hard time stop
                if bars_held >= hold_bars_capped:
                    exit_now = True
                else:
                    # efficiency decay exit, recomputed with same window n
                    eff_val = eff.iat[i]
                    if pd.notna(eff_val) and eff_val < (eff_thr / 2.0):
                        exit_now = True

                if exit_now:
                    # never exit on hour-0 bar; push to next bar (04:00)
                    if is_hour0.iat[i]:
                        if i + 1 < n_bars:
                            exits.iat[i + 1] = True
                            in_position = False
                            entry_idx = -1
                            i += 1
                        else:
                            # no next bar available; force exit here anyway
                            exits.iat[i] = True
                            in_position = False
                            entry_idx = -1
                    else:
                        exits.iat[i] = True
                        in_position = False
                        entry_idx = -1
        i += 1

    return entries, exits