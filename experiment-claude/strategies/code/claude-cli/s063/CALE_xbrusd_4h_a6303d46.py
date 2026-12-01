import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12, 20, "int"),
    "hora_salida": (0, 8, "int"),
    "atr_n": (5, 30, "int"),
    "vol_pct": (30.0, 90.0, "float"),
    "lookback": (100, 400, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, hora_entrada, hora_salida, atr_n, vol_pct, lookback):
    atr = _atr(df, atr_n)

    # percentil rolling del ATR, calculado solo con barras cerradas pasadas
    atr_percentile = atr.rolling(lookback, min_periods=atr_n).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["dayofweek"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, hora_entrada, hora_salida, atr_n, vol_pct, lookback):
    ind = indicators(df, hora_entrada, hora_salida, atr_n, vol_pct, lookback)

    dow = ind["dayofweek"]
    hour = ind["hour"]

    is_friday_entry_hour = (dow == 4) & (hour == hora_entrada)
    low_vol_regime = ind["atr_percentile"] < vol_pct

    entries = is_friday_entry_hour & low_vol_regime
    entries = entries.fillna(False)

    is_monday_exit_hour = (dow == 0) & (hour == hora_salida)
    is_monday_exit_hour = is_monday_exit_hour.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    monday_exit_arr = is_monday_exit_hour.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    max_wait_bars = 24  # tope de seguridad para localizar la barra de lunes tras festivos (no escala la posicion)

    for i in range(n):
        if in_position:
            waited = i - entry_idx
            if monday_exit_arr[i]:
                exits_arr[i] = True
                in_position = False
            elif waited >= max_wait_bars:
                exits_arr[i] = True
                in_position = False

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            # si la entrada y la salida caen en la misma barra (caso degenerado), no cerrar en la misma vela
            if exits_arr[i]:
                exits_arr[i] = False

    entries_s = pd.Series(entries_arr, index=df.index)
    exits_s = pd.Series(exits_arr, index=df.index)
    return entries_s, exits_s