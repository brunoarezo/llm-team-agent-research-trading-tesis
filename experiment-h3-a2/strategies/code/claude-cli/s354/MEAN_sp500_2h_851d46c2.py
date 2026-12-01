import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rsi_periodo": (2, 10, "int"),
    "rsi_umbral": (10.0, 30.0, "float"),
    "rsi_salida": (45.0, 70.0, "float"),
    "ma_largo": (80, 250, "int"),
    "hold_max": (3, 15, "int"),
}


def _rsi(close, periodo):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / periodo, min_periods=periodo, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / periodo, min_periods=periodo, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, rsi_periodo, rsi_umbral, rsi_salida, ma_largo, hold_max):
    close = df["close"]

    rsi = _rsi(close, rsi_periodo)
    ma_larga = close.rolling(ma_largo, min_periods=ma_largo).mean()
    retroceso = close - close.shift(3)

    out = pd.DataFrame(index=df.index)
    out["rsi"] = rsi
    out["ma_larga"] = ma_larga
    out["tendencia_alcista"] = (close > ma_larga).astype(float)
    out["retroceso_3b"] = retroceso
    out["rsi_umbral_ref"] = rsi_umbral
    out["rsi_salida_ref"] = rsi_salida
    out["hold_max_ref"] = float(hold_max)
    return out


def generate_signals(df, rsi_periodo, rsi_umbral, rsi_salida, ma_largo, hold_max):
    close = df["close"]

    rsi = _rsi(close, rsi_periodo)
    ma_larga = close.rolling(ma_largo, min_periods=ma_largo).mean()
    n_atras = 3
    retroceso_confirmado = close < close.shift(n_atras)

    entries = (
        (rsi < rsi_umbral)
        & (close > ma_larga)
        & retroceso_confirmado
    ).fillna(False)

    rsi_exit = (rsi > rsi_salida).fillna(False)

    exits = pd.Series(False, index=df.index)
    in_pos = False
    bars_in_pos = 0
    entries_arr = entries.values
    rsi_exit_arr = rsi_exit.values
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_pos:
            bars_in_pos += 1
            if rsi_exit_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
        if not in_pos and entries_arr[i] and not exits_arr[i]:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits