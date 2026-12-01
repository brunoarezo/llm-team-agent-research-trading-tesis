import pandas as pd
import numpy as np

PARAM_SPACE = {
    "exp_mult": (1.0, 2.5, "float"),
    "trend_len": (20, 250, "int"),
    "atr_trail": (1.0, 5.0, "float"),
}


def indicators(df, exp_mult, trend_len, atr_trail):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr100 = tr.rolling(window=100, min_periods=100).mean()
    sma_trend = close.shift(1).rolling(window=trend_len, min_periods=trend_len).mean()

    expansion_ratio = tr / atr100
    expanded = expansion_ratio >= exp_mult
    direction_up = close > prev_close
    above_trend = close > sma_trend

    trigger = expanded & direction_up & above_trend

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr100": atr100,
            "expansion_ratio": expansion_ratio,
            "sma_trend": sma_trend,
            "expanded": expanded,
            "direction_up": direction_up,
            "above_trend": above_trend,
            "trigger": trigger,
        },
        index=df.index,
    )
    return out


def generate_signals(df, exp_mult, trend_len, atr_trail):
    ind = indicators(df, exp_mult, trend_len, atr_trail)
    close = df["close"]

    trigger = ind["trigger"].fillna(False)
    atr100 = ind["atr100"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    max_close_since_entry = -np.inf

    # Signal computed on bar i (using data up to and including bar i),
    # execution happens on bar i+1 (next bar), consistent with "entra en
    # la barra siguiente al cierre".
    for i in range(1, n):
        if in_position:
            c = close.iloc[i]
            if c > max_close_since_entry:
                max_close_since_entry = c

            atr_val = atr100.iloc[entry_idx] if entry_idx is not None else np.nan
            # use current ATR100 value (constant-ish, not re-estimated per trade
            # beyond normal rolling calc) to define trailing stop
            atr_now = atr100.iloc[i]
            if pd.notna(atr_now):
                stop_level = max_close_since_entry - atr_trail * atr_now
                if c <= stop_level:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = None
                    max_close_since_entry = -np.inf
                    continue

        else:
            prev_signal = trigger.iloc[i - 1]
            if prev_signal:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                max_close_since_entry = close.iloc[i]

    return entries, exits