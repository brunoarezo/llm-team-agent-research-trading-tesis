import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_barras": (2, 8, "int"),
    "h_ini": (14, 17, "int"),
    "h_fin": (17, 20, "int"),
    "h_salida": (19, 22, "int"),
    "s_atr": (0.5, 3.0, "float"),
}


def _atr(df, periodo=20):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, k_barras, h_ini, h_fin, h_salida, s_atr):
    close = df["close"]

    sma200 = close.rolling(200, min_periods=200).mean()
    atr20 = _atr(df, 20)

    roll_min_prev = close.shift(1).rolling(k_barras, min_periods=k_barras).min()
    roll_max_prev = close.shift(1).rolling(k_barras, min_periods=k_barras).max()

    hora = df.index.hour
    en_franja = (hora >= h_ini) & (hora < h_fin)
    en_hora_salida = hora >= h_salida

    debilidad = close < roll_min_prev
    tendencia_alcista = close > sma200

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["sma200"] = sma200
    out["atr20"] = atr20
    out["roll_min_prev"] = roll_min_prev
    out["roll_max_prev"] = roll_max_prev
    out["en_franja"] = en_franja.astype(float)
    out["en_hora_salida"] = en_hora_salida.astype(float)
    out["debilidad"] = debilidad.astype(float)
    out["tendencia_alcista"] = tendencia_alcista.astype(float)

    return out


def generate_signals(df, k_barras, h_ini, h_fin, h_salida, s_atr):
    ind = indicators(df, k_barras, h_ini, h_fin, h_salida, s_atr)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_signal = (
        (ind["en_franja"] > 0)
        & (ind["debilidad"] > 0)
        & (ind["tendencia_alcista"] > 0)
        & ind["roll_min_prev"].notna()
        & ind["sma200"].notna()
        & ind["atr20"].notna()
    )

    close_vals = close.values
    hour_vals = df.index.hour.values
    entry_sig_vals = entry_signal.values
    roll_max_prev_vals = ind["roll_max_prev"].values
    atr_vals = ind["atr20"].values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    stop_price = np.nan
    target_max = np.nan

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                stop_price = entry_price - s_atr * atr_vals[i]
                target_max = roll_max_prev_vals[i]
                entries_arr[i] = True
        else:
            c = close_vals[i]
            h = hour_vals[i]
            exit_now = False

            if h >= h_salida:
                exit_now = True
            elif not np.isnan(target_max) and c > target_max:
                exit_now = True
            elif c < stop_price:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan
                target_max = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits