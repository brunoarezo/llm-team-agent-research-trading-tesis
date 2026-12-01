import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buf": (0.1, 1.2, "float"),
    "na": (20, 130, "int"),
    "hold": (15, 110, "int"),
}

BROKER_HOURS_ILLIQUID = [4, 6, 8, 10]
BROKER_HOURS_LIQUID = [16, 18, 20, 22]


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, buf, na, hold):
    hour = df.index.hour
    day = df.index.normalize()

    illiquid_mask = pd.Series(np.isin(hour, BROKER_HOURS_ILLIQUID), index=df.index)
    liquid_mask = pd.Series(np.isin(hour, BROKER_HOURS_LIQUID), index=df.index)

    # High de las barras iliquidas, solo donde corresponde (resto NaN)
    illiquid_high = df["high"].where(illiquid_mask)

    # Nivel(d): maximo acumulado de los highs iliquidos del dia, propagado
    # hacia adelante dentro del mismo dia (solo usa datos cerrados, pasados).
    day_group = illiquid_high.groupby(day)
    nivel_running = day_group.cummax()
    # Propagar el ultimo valor conocido dentro del dia (forward fill normal,
    # nunca hacia atras).
    nivel = nivel_running.groupby(day).ffill()
    nivel = nivel.ffill()  # por si el dia no tuvo aun ninguna barra iliquida

    tr = _true_range(df)
    atr = tr.rolling(window=na, min_periods=na).mean().shift(1)

    threshold = nivel + buf * atr

    out = pd.DataFrame(index=df.index)
    out["nivel"] = nivel
    out["atr"] = atr
    out["threshold"] = threshold
    out["illiquid_mask"] = illiquid_mask
    out["liquid_mask"] = liquid_mask
    out["close"] = df["close"]
    return out


def generate_signals(df, buf, na, hold):
    ind = indicators(df, buf, na, hold)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    nivel = ind["nivel"].values
    threshold = ind["threshold"].values
    liquid_mask = ind["liquid_mask"].values
    close = df["close"].values

    valid = ~pd.isna(nivel) & ~pd.isna(threshold)

    in_position = False
    entry_idx = -1
    entry_nivel = np.nan

    for i in range(n):
        if not in_position:
            if liquid_mask[i] and valid[i] and close[i] > threshold[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_nivel = nivel[i]
        else:
            bars_held = i - entry_idx
            clock_exit = bars_held >= hold
            invalidation_exit = (i > entry_idx) and (not np.isnan(entry_nivel)) and (close[i] < entry_nivel)

            if clock_exit or invalidation_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_nivel = np.nan

    return entries, exits