import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_in": (10, 80, "int"),
    "k_atr": (1.0, 6.0, "float"),
    "n_atr": (10, 80, "int"),
}


def indicators(df, n_in, k_atr, n_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Techo de cierres de las n_in barras previas, excluyendo la actual
    ch = close.shift(1).rolling(window=n_in, min_periods=n_in).max()

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["ch"] = ch
    out["atr"] = atr
    out["tr"] = tr
    return out


def generate_signals(df, n_in, k_atr, n_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ch = close.shift(1).rolling(window=n_in, min_periods=n_in).max()

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hours = df.index.hour

    in_position = False
    entry_idx = -1
    max_close_since_entry = -np.inf
    atr_entry = np.nan
    bars_held = 0
    just_exited = False
    pending_exit = False  # exit signaled but deferred due to 00:00 bar

    close_vals = close.values
    ch_vals = ch.values
    atr_vals = atr.values

    for i in range(n):
        c = close_vals[i]

        if in_position:
            bars_held += 1
            if c > max_close_since_entry:
                max_close_since_entry = c

            exit_condition = False
            if not np.isnan(atr_entry):
                if max_close_since_entry - k_atr * atr_entry > c:
                    exit_condition = True
            if bars_held >= 6 * n_in:
                exit_condition = True

            if pending_exit:
                # deferred from previous 00:00 bar, execute now at this close
                exits.iloc[i] = True
                in_position = False
                pending_exit = False
                just_exited = True
                continue

            if exit_condition:
                if hours[i] == 0:
                    # defer to next bar's close
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    just_exited = True
            continue

        # not in position: check entry
        if just_exited:
            # no reentry on same bar as exit
            just_exited = False
            continue

        if np.isnan(ch_vals[i]):
            continue
        if hours[i] == 0:
            continue
        if c > ch_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            max_close_since_entry = c
            atr_entry = atr_vals[i]
            bars_held = 0

    return entries, exits