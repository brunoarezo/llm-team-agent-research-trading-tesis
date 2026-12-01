import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 6, "int"),
    "hora_salida": (0, 6, "int"),
    "n_atr": (5, 40, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "pct_obj": (0.3, 2.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, hora_entrada, hora_salida, n_atr, mult_vol, pct_obj):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_median500 = atr.rolling(window=500, min_periods=n_atr).median()

    # Retorno de la última sesión completa del viernes: close de la última
    # barra del viernes vs close de la barra anterior (última hora del viernes).
    is_friday = pd.Series(dow == 4, index=idx)
    friday_close = df["close"].where(is_friday).ffill()
    friday_prev_close = df["close"].shift(1).where(is_friday).ffill()
    friday_return = (friday_close - friday_prev_close) / friday_prev_close

    out = pd.DataFrame(index=idx)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_median500"] = atr_median500
    out["vol_ratio"] = atr / atr_median500
    out["friday_return"] = friday_return
    out["dow"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, hora_entrada, hora_salida, n_atr, mult_vol, pct_obj):
    ind = indicators(df, hora_entrada, hora_salida, n_atr, mult_vol, pct_obj)
    idx = df.index

    is_monday_entry_hour = (ind["dow"] == 0) & (ind["hour"] == hora_entrada)
    concession_exists = ind["friday_return"] < 0
    vol_ok = ind["vol_ratio"] <= mult_vol

    entries = is_monday_entry_hour & concession_exists & vol_ok
    entries = entries.fillna(False)

    is_tuesday_exit_hour = (ind["dow"] == 1) & (ind["hour"] == hora_salida)

    # Salida por recuperación de precio: desde la entrada, si el close sube
    # pct_obj veces el ATR de n_atr barras registrado en el momento de la entrada.
    entry_price = pd.Series(np.where(entries, df["close"], np.nan), index=idx)
    entry_price = entry_price.ffill()

    entry_atr = pd.Series(np.where(entries, ind["atr"], np.nan), index=idx)
    entry_atr = entry_atr.ffill()

    target_price = entry_price + pct_obj * entry_atr
    profit_exit = (df["close"] >= target_price) & entry_price.notna()

    exits = (is_tuesday_exit_hour | profit_exit).fillna(False)

    return entries, exits