import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "ma_n": (10, 60, "int"),
    "k_atr": (0.0, 3.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, dia_entrada, ma_n, k_atr, hold_bars):
    ma = df["close"].rolling(ma_n, min_periods=ma_n).mean()
    atr = _atr(df, ma_n)
    umbral_inferior = ma - k_atr * atr
    dow = df.index.dayofweek
    es_primera_barra_dia = pd.Series(dow, index=df.index).ne(
        pd.Series(dow, index=df.index).shift(1)
    )
    es_primera_barra_dia.iloc[0] = True

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["umbral_inferior"] = umbral_inferior
    out["dow"] = dow
    out["es_dia_entrada"] = (dow == int(round(dia_entrada)))
    out["es_primera_barra_dia"] = es_primera_barra_dia
    out["descuento"] = df["close"] < umbral_inferior
    return out


def generate_signals(df, dia_entrada, ma_n, k_atr, hold_bars):
    ind = indicators(df, dia_entrada, ma_n, k_atr, hold_bars)

    close_prev = df["close"].shift(1)
    ma_prev = ind["ma"].shift(1)
    umbral_prev = ind["umbral_inferior"].shift(1)

    condicion_entrada = (
        ind["es_primera_barra_dia"]
        & ind["es_dia_entrada"]
        & (close_prev < umbral_prev)
    )

    valid = ma_prev.notna() & close_prev.notna()
    entries = (condicion_entrada & valid).fillna(False)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    ma_vals = ind["ma"].to_numpy()
    hb = int(round(hold_bars))

    in_position = False
    exit_target = -1
    for i in range(n):
        if in_position:
            supera_media = (not np.isnan(ma_vals[i])) and (close_vals[i] > ma_vals[i])
            if i >= exit_target or supera_media:
                exit_arr[i] = True
                in_position = False

        if entries.iloc[i] and not in_position:
            in_position = True
            exit_target = i + hb

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits