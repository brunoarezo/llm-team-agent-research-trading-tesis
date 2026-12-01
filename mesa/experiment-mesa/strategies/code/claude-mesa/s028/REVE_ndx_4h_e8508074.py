import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (8, 22, "int"),
    "sobretiro_min": (0.25, 0.8, "float"),
    "tenencia": (4, 8, "int"),
}


def indicators(df, ventana, sobretiro_min, tenencia):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    prev_low_min = low.shift(1).rolling(ventana).min()

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()

    overshoot_atr = (prev_low_min - close) / atr20

    hour = df.index.hour
    decision_hour = pd.Series(hour, index=df.index).isin([12, 16, 20])

    desc = (close < close.shift(1)) & (close.shift(1) < close.shift(2))

    recovered_level = close.shift(1).rolling(2).max()

    out = pd.DataFrame(index=df.index)
    out["prev_low_min"] = prev_low_min
    out["atr20"] = atr20
    out["overshoot_atr"] = overshoot_atr
    out["decision_hour"] = decision_hour
    out["desc_closes"] = desc
    out["recovered_level"] = recovered_level
    return out


def generate_signals(df, ventana, sobretiro_min, tenencia):
    ind = indicators(df, ventana, sobretiro_min, tenencia)

    close = df["close"]

    cond_below = close < ind["prev_low_min"]
    cond_overshoot = ind["overshoot_atr"] >= sobretiro_min
    cond_desc = ind["desc_closes"]
    cond_hour = ind["decision_hour"]

    valid = (
        ind["prev_low_min"].notna()
        & ind["atr20"].notna()
        & (ind["atr20"] > 0)
    )

    entries = cond_below & cond_overshoot & cond_desc & cond_hour & valid
    entries = entries.fillna(False)

    n = len(df)
    hour = df.index.hour
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        level = ind["recovered_level"].iloc[i]
        if pd.isna(level):
            exit_pos = min(i + tenencia, n - 1)
        else:
            exit_pos = None
            limit = min(i + tenencia, n - 1)
            for j in range(i + 1, limit + 1):
                if close.iloc[j] > level:
                    exit_pos = j
                    break
            if exit_pos is None:
                exit_pos = limit

        if hour[exit_pos] == 0 and exit_pos < n - 1:
            exit_pos += 1

        exits.iloc[exit_pos] = True

    return entries, exits