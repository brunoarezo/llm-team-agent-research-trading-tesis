import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (80, 250, "int"),
    "n_corto": (10, 40, "int"),
    "k_prof": (0.5, 3.0, "float"),
    "hold_max": (10, 60, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, period=14):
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
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, n_largo, n_corto, k_prof, hold_max, stop_atr):
    close = df["close"]
    low = df["low"]

    sma_largo = close.rolling(n_largo, min_periods=n_largo).mean()
    sma_corto = close.rolling(n_corto, min_periods=n_corto).mean()
    atr14 = _atr(df, 14)

    profundidad_retroceso = (sma_largo - low) / atr14
    stop_line = sma_largo - stop_atr * atr14

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["atr14"] = atr14
    out["profundidad_retroceso"] = profundidad_retroceso
    out["stop_line"] = stop_line
    return out


def generate_signals(df, n_largo, n_corto, k_prof, hold_max, stop_atr):
    close = df["close"]
    ind = indicators(df, n_largo, n_corto, k_prof, hold_max, stop_atr)

    sma_largo = ind["sma_largo"]
    sma_corto = ind["sma_corto"]
    profundidad_retroceso = ind["profundidad_retroceso"]
    stop_line = ind["stop_line"]

    regimen_carry = close > sma_largo
    retroceso_somero_en_curso = close < sma_corto
    retroceso_no_profundo = profundidad_retroceso < k_prof

    entries_raw = regimen_carry & retroceso_somero_en_curso & retroceso_no_profundo
    entries_raw = entries_raw.fillna(False)

    valid = sma_largo.notna() & sma_corto.notna() & profundidad_retroceso.notna()
    entries_raw = entries_raw & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    sma_corto_vals = sma_corto.values
    stop_line_vals = stop_line.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            resuelto = close_vals[i] > sma_corto_vals[i] if not np.isnan(sma_corto_vals[i]) else False
            ruptura = close_vals[i] < stop_line_vals[i] if not np.isnan(stop_line_vals[i]) else False
            vencido = bars_in_trade >= hold_max

            if resuelto or ruptura or vencido:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits