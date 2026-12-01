import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 21, "int"),
    "k_barras": (3, 10, "int"),
    "umbral_ret": (0.3, 2.5, "float"),
    "hold_bars": (4, 30, "int"),
    "tp_atr": (0.5, 3.0, "float"),
}


def _atr(df, periodo=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, hora_entrada, k_barras, umbral_ret, hold_bars, tp_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr14 = _atr(df, 14)

    # retorno acumulado de las ultimas k_barras barras (usando solo datos ya cerrados)
    ret_k = close / close.shift(k_barras) - 1.0

    # rango (high/low) de las ultimas k_barras barras cerradas
    roll_high = high.rolling(k_barras, min_periods=k_barras).max()
    roll_low = low.rolling(k_barras, min_periods=k_barras).min()
    rango = roll_high - roll_low

    # posicion del cierre actual dentro de ese rango: 0 = extremo inferior, 1 = extremo superior
    pos_en_rango = (close - roll_low) / rango.replace(0, np.nan)

    is_friday = pd.Series(df.index.dayofweek == 4, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    en_ventana_viernes = is_friday & (hour >= hora_entrada)

    ret_umbral = -umbral_ret * (atr14 / close)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["ret_k"] = ret_k
    out["rango_k"] = rango
    out["pos_en_rango"] = pos_en_rango
    out["en_ventana_viernes"] = en_ventana_viernes.astype(float)
    out["ret_umbral"] = ret_umbral
    return out


def generate_signals(df, hora_entrada, k_barras, umbral_ret, hold_bars, tp_atr):
    ind = indicators(df, hora_entrada, k_barras, umbral_ret, hold_bars, tp_atr)

    close = df["close"]
    n = len(df)

    debilidad = (ind["ret_k"] < ind["ret_umbral"]) & (ind["pos_en_rango"] <= (1.0 / 3.0))
    condicion_entrada = (ind["en_ventana_viernes"] > 0.5) & debilidad
    condicion_entrada = condicion_entrada.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_friday = pd.Series(df.index.dayofweek == 4, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    in_position = False
    entry_price = None
    entry_atr = None
    bars_in_pos = 0
    reopen_count = 0
    last_friday_signal_bar = None

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            price = close.iloc[i]

            reopened = (not is_friday.iloc[i]) or (hour.iloc[i] < hora_entrada)
            if reopened:
                reopen_count += 1

            tp_reached = (entry_atr is not None) and (price - entry_price >= tp_atr * entry_atr)

            exit_now = False
            if reopen_count >= hold_bars:
                exit_now = True
            if tp_reached:
                exit_now = True
            if bars_in_pos >= 40:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                entry_atr = None
                bars_in_pos = 0
                reopen_count = 0
            continue

        if condicion_entrada.iloc[i] and not pd.isna(ind["atr14"].iloc[i]):
            entries.iloc[i] = True
            in_position = True
            entry_price = close.iloc[i]
            entry_atr = ind["atr14"].iloc[i]
            bars_in_pos = 0
            reopen_count = 0

    return entries, exits