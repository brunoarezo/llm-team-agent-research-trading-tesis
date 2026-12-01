import pandas as pd
import numpy as np

PARAM_SPACE = {
    "settle_hour": (14, 23, "int"),
    "lookback": (40, 300, "int"),
    "move_pct": (0.05, 0.4, "float"),
    "revert_frac": (0.2, 0.8, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, settle_hour, lookback, move_pct, revert_frac, hold_bars):
    close = df["close"]
    open_ = df["open"]

    bar_return = (close - open_) / open_

    is_settle = pd.Series(df.index.hour == settle_hour, index=df.index)

    # Retorno de la barra de liquidación, NaN en las demás barras
    settle_return = bar_return.where(is_settle)

    # Percentil rolling (causal) del retorno de liquidación sobre las
    # últimas `lookback` ocurrencias de esa misma hora, excluyendo la
    # barra actual (shift(1) antes del rolling).
    settle_return_hist = settle_return.shift(1)

    def _rank_pct(x):
        if len(x) < 2 or np.isnan(x[-1]):
            return np.nan
        current = x[-1]
        hist = x[:-1]
        hist = hist[~np.isnan(hist)]
        if len(hist) == 0:
            return np.nan
        return (hist < current).sum() / len(hist)

    # Construimos la serie solo con los valores de la hora de liquidación
    # para no desperdiciar la ventana con NaNs de otras horas.
    settle_only = settle_return[is_settle]
    settle_only_hist = settle_only.shift(1)
    combined = pd.concat([settle_only_hist, settle_only], axis=1)
    combined.columns = ["hist_placeholder", "current"]

    rolling_rank = pd.Series(np.nan, index=settle_only.index)
    values = settle_only.values
    for i in range(len(values)):
        current = values[i]
        start = max(0, i - lookback)
        hist = values[start:i]
        hist = hist[~np.isnan(hist)]
        if np.isnan(current) or len(hist) < 5:
            continue
        rolling_rank.iloc[i] = (hist < current).mean()

    percentile_rank = pd.Series(np.nan, index=df.index)
    percentile_rank.loc[rolling_rank.index] = rolling_rank.values

    settle_return_full = pd.Series(np.nan, index=df.index)
    settle_return_full.loc[settle_return.index] = settle_return.values

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["is_settle_hour"] = is_settle.astype(float)
    out["settle_return"] = settle_return_full
    out["settle_percentile_rank"] = percentile_rank
    out["anomalous_low"] = (percentile_rank < move_pct).astype(float)
    return out


def generate_signals(df, settle_hour, lookback, move_pct, revert_frac, hold_bars):
    ind = indicators(df, settle_hour, lookback, move_pct, revert_frac, hold_bars)
    close = df["close"]
    open_ = df["open"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_settle = ind["is_settle_hour"].astype(bool).values
    anomalous = ind["anomalous_low"].astype(bool).values
    settle_ret = ind["settle_return"].values
    opens = open_.values
    closes = close.values

    in_position = False
    entry_idx = None
    entry_price = None
    target_price = None
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            reached_target = closes[i] >= target_price
            timed_out = bars_held >= hold_bars
            if reached_target or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
            continue

        # Señal de entrada: la barra ANTERIOR fue la barra de liquidación
        # anómala (venta excesiva); entramos en la apertura de esta barra.
        if i > 0 and is_settle[i - 1] and anomalous[i - 1] and not np.isnan(settle_ret[i - 1]):
            prior_open = opens[i - 1]
            displaced_amount = prior_open * abs(settle_ret[i - 1])
            entry_price = opens[i]
            target_price = entry_price + revert_frac * displaced_amount
            entries.iloc[i] = True
            in_position = True
            bars_held = 0

    return entries, exits