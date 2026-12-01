import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_hi": (20, 55, "int"),
    "e_lo": (0.1, 0.4, "float"),
    "e_hi": (0.8, 1.6, "float"),
    "h": (10, 90, "int"),
}


def indicators(df, n_hi, e_lo, e_hi, h):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr24 = tr.rolling(24).mean()

    nivel = close.shift(1).rolling(n_hi).max()
    sobrepaso = (close - nivel) / atr24

    is_operable = df.index.hour != 0

    out = pd.DataFrame(index=df.index)
    out["nivel"] = nivel
    out["atr24"] = atr24
    out["sobrepaso"] = sobrepaso
    out["is_operable"] = is_operable
    return out


def generate_signals(df, n_hi, e_lo, e_hi, h):
    ind = indicators(df, n_hi, e_lo, e_hi, h)
    close = df["close"]
    nivel = ind["nivel"]
    sobrepaso = ind["sobrepaso"]
    atr24 = ind["atr24"]
    is_operable = ind["is_operable"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    rompe = close > nivel
    en_banda = (sobrepaso >= e_lo) & (sobrepaso <= e_hi)
    rompe_prev = rompe.shift(1)
    primera_confirmacion = rompe & (~rompe_prev.fillna(False))

    entry_signal = (
        is_operable
        & entry_candidate_valid(close, nivel, sobrepaso, e_lo, e_hi, rompe, primera_confirmacion)
    )

    fail_condition = close < (nivel - 0.75 * atr24)

    in_position = False
    bars_in_pos = 0

    close_vals = close.values
    nivel_vals = nivel.values
    fail_vals = fail_condition.values
    entry_vals = entry_signal.values
    operable_vals = is_operable.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if operable_vals[i]:
                if bool(fail_vals[i]) or bars_in_pos >= h:
                    exits.iloc[i] = True
                    in_position = False
                    bars_in_pos = 0

    return entries, exits


def entry_candidate_valid(close, nivel, sobrepaso, e_lo, e_hi, rompe, primera_confirmacion):
    cond_rompe = rompe
    cond_banda = (sobrepaso >= e_lo) & (sobrepaso <= e_hi)
    cond_primera = primera_confirmacion
    valid = cond_rompe & cond_banda & cond_primera
    return valid.fillna(False)