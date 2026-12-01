import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_dn": (2, 8, "int"),
    "k_sig": (1.0, 3.0, "float"),
    "t_frac": (0.5, 1.5, "float"),
    "hold_mult": (1, 5, "int"),
}


def indicators(df, n_dn, k_sig, t_frac, hold_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr48 = tr.rolling(48, min_periods=48).mean()

    # caida acumulada de cierre a cierre de las ultimas n_dn barras (en precio)
    cum_drop = close - close.shift(n_dn)
    threshold = -k_sig * atr48 * math.sqrt(n_dn)

    # maximo de los cierres de las n_dn+1 barras PREVIAS a la barra actual
    # (si la barra actual fuera la de entrada, esto excluye el propio cierre de entrada)
    rolling_max_prev = close.shift(1).rolling(n_dn + 1, min_periods=n_dn + 1).max()

    broker_hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "atr48": atr48,
            "cum_drop": cum_drop,
            "threshold": threshold,
            "rolling_max_prev": rolling_max_prev,
            "broker_hour": broker_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_dn, k_sig, t_frac, hold_mult):
    ind = indicators(df, n_dn, k_sig, t_frac, hold_mult)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold_limit_bars = hold_mult * 6

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target_price = np.nan
    stop_price = np.nan
    pending_exit_next_bar = False

    atr48 = ind["atr48"].values
    cum_drop = ind["cum_drop"].values
    threshold = ind["threshold"].values
    rolling_max_prev = ind["rolling_max_prev"].values
    broker_hour = ind["broker_hour"].values
    close_vals = close.values

    for i in range(n):
        if pending_exit_next_bar:
            exits.iloc[i] = True
            pending_exit_next_bar = False
            in_position = False
            entry_idx = -1
            entry_price = np.nan
            target_price = np.nan
            stop_price = np.nan
            continue

        if not in_position:
            hour = broker_hour[i]
            if hour == 0:
                continue
            if not (17 <= hour <= 22):
                continue
            if np.isnan(atr48[i]) or np.isnan(cum_drop[i]) or np.isnan(threshold[i]) or np.isnan(rolling_max_prev[i]):
                continue
            if cum_drop[i] <= threshold[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                target_price = entry_price + t_frac * (rolling_max_prev[i] - entry_price)
                stop_price = entry_price - 2.0 * atr48[i]
        else:
            bars_held = i - entry_idx
            hit_target = close_vals[i] >= target_price
            hit_stop = close_vals[i] <= stop_price
            hit_budget = bars_held >= hold_limit_bars

            if hit_target or hit_stop or hit_budget:
                if broker_hour[i] == 0:
                    # la barra 00:00 no es operable: diferir la salida a la barra de 00:30
                    pending_exit_next_bar = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
                    entry_price = np.nan
                    target_price = np.nan
                    stop_price = np.nan

    return entries, exits