import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_in": (12, 23, "int"),
    "rv_max": (0.3, 0.9, "float"),
    "h_out": (2, 16, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, h_in, rv_max, h_out):
    close = df["close"]

    # retornos logaritmicos al cuadrado, sobre TODAS las barras
    log_ret = np.log(close / close.shift(1))
    r2 = log_ret ** 2

    rv_corta = r2.rolling(window=48, min_periods=48).mean()
    rv_larga = r2.rolling(window=480, min_periods=480).mean()

    rv_ratio = rv_corta / rv_larga.replace(0, np.nan)

    tr = _true_range(df)
    atr48 = tr.rolling(window=48, min_periods=48).mean()

    out = pd.DataFrame(
        {
            "rv_corta": rv_corta,
            "rv_larga": rv_larga,
            "rv_ratio": rv_ratio,
            "atr48": atr48,
        },
        index=df.index,
    )
    return out


def generate_signals(df, h_in, rv_max, h_out):
    ind = indicators(df, h_in, rv_max, h_out)
    close = df["close"]
    rv_ratio = ind["rv_ratio"]
    atr48 = ind["atr48"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    STOP_ATR_MULT = 4.0  # constante, no es parametro: no hay barras dentro del hueco

    in_position = False
    entry_price = None
    entry_atr = None
    entry_idx = None
    extra_shift = 0  # desplazamiento del objetivo si la barra de salida cae en 00:00

    idx = df.index

    for i in range(n):
        ts = idx[i]

        if not in_position:
            is_friday = ts.weekday() == 4  # 0=lunes ... 4=viernes
            is_entry_hour = (ts.hour == h_in) and (ts.minute == 0) and (ts.hour != 0)
            ratio_val = rv_ratio.iloc[i]
            atr_val = atr48.iloc[i]

            if (
                is_friday
                and is_entry_hour
                and pd.notna(ratio_val)
                and pd.notna(atr_val)
                and ratio_val <= rv_max
            ):
                entries.iloc[i] = True
                in_position = True
                entry_price = close.iloc[i]
                entry_atr = atr_val
                entry_idx = i
                extra_shift = 0
        else:
            bars_since_entry = i - entry_idx

            # stop solo puede dispararse ya pasada la reapertura (bars_since_entry >= 1)
            if bars_since_entry >= 1 and pd.notna(entry_atr):
                stop_level = entry_price - STOP_ATR_MULT * entry_atr
                if close.iloc[i] < stop_level:
                    exits.iloc[i] = True
                    in_position = False
                    entry_price = None
                    entry_atr = None
                    entry_idx = None
                    extra_shift = 0
                    continue

            target = h_out + extra_shift
            if bars_since_entry == target:
                if ts.hour == 0 and ts.minute == 0:
                    # la barra objetivo es la de las 00:00: se sale en la siguiente
                    extra_shift += 1
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_price = None
                    entry_atr = None
                    entry_idx = None
                    extra_shift = 0

    return entries, exits