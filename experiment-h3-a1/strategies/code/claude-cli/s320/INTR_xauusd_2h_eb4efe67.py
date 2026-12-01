import pandas as pd
import numpy as np

PARAM_SPACE = {
    "open_bars": (1, 6, "int"),
    "thr": (0.1, 2.0, "float"),
    "hold_bars": (1, 10, "int"),
    "atr_period": (5, 30, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    # Usar solo barras cerradas ANTERIORES a la barra actual.
    return atr.shift(1)


def indicators(df, open_bars, thr, hold_bars, atr_period):
    close = df["close"]
    is_monday = df.index.dayofweek == 0

    # Cierre de referencia (última barra no-lunes conocida hasta el momento),
    # propagado solo hacia adelante en el tiempo (sin fuga de información).
    non_monday_close = close.where(~is_monday)
    ref_close = non_monday_close.ffill()

    # Numero de barra dentro de cada dia (0-indexado), causal.
    day_key = pd.Series(df.index.date, index=df.index)
    bar_in_day = day_key.groupby(day_key).cumcount()
    bar_in_day = pd.Series(bar_in_day.values, index=df.index)

    atr = _atr(df, atr_period)

    ret_from_friday = (close / ref_close) - 1.0
    atr_pct = atr / ref_close
    threshold_level = thr * atr_pct

    is_trigger_bar = is_monday & (bar_in_day.values == (open_bars - 1))

    out = pd.DataFrame(index=df.index)
    out["ref_close"] = ref_close
    out["ret_from_friday"] = ret_from_friday
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["threshold_level"] = threshold_level
    out["is_trigger_bar"] = is_trigger_bar
    out["bar_in_day"] = bar_in_day.values
    return out


def generate_signals(df, open_bars, thr, hold_bars, atr_period):
    ind = indicators(df, open_bars, thr, hold_bars, atr_period)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid_trigger = (
        ind["is_trigger_bar"]
        & ind["ref_close"].notna()
        & ind["atr"].notna()
        & (ind["ret_from_friday"] > 0)
        & (ind["ret_from_friday"] > ind["threshold_level"])
    )

    entry_positions = np.where(valid_trigger.values)[0]
    n = len(df)
    close_vals = df["close"].values
    ref_close_vals = ind["ref_close"].values

    last_exit_pos = -1
    for pos in entry_positions:
        if pos <= last_exit_pos:
            # Ya hay una operacion abierta que cubre esta barra; evitar solapar.
            continue

        entries.iloc[pos] = True
        ref = ref_close_vals[pos]

        exit_pos = min(pos + hold_bars, n - 1)
        for j in range(pos + 1, min(pos + hold_bars, n - 1) + 1):
            if close_vals[j] < ref:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits