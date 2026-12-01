import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 21, "int"),
    "n_atr_med": (15, 60, "int"),
    "f_calma": (0.7, 1.3, "float"),
    "r_max": (0.003, 0.02, "float"),
    "hold_bars": (4, 20, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, n_atr, n_atr_med, f_calma, r_max, hold_bars):
    atr = _atr(df, n_atr)
    atr_media = atr.rolling(n_atr_med, min_periods=n_atr_med).mean()

    dia_semana = df.index.dayofweek
    dias_senal = [1, 2, 3]  # martes, miércoles, jueves: fuera de aperturas/cierres de semana
    es_dia_senal = pd.Series(np.isin(dia_semana, dias_senal), index=df.index)

    close_prev = df["close"].shift(1)
    close_prev2 = df["close"].shift(2)
    ret_sesion_previa = close_prev / close_prev2 - 1.0

    calma = atr < (f_calma * atr_media)
    no_euforia = ret_sesion_previa < r_max

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_media"] = atr_media
    out["ret_sesion_previa"] = ret_sesion_previa
    out["es_dia_senal"] = es_dia_senal.astype(float)
    out["calma"] = calma.astype(float)
    out["no_euforia"] = no_euforia.astype(float)
    return out


def generate_signals(df, n_atr, n_atr_med, f_calma, r_max, hold_bars):
    ind = indicators(df, n_atr, n_atr_med, f_calma, r_max, hold_bars)

    dia_semana = df.index.dayofweek
    es_primer_barra_dia = pd.Series(dia_semana, index=df.index).ne(
        pd.Series(dia_semana, index=df.index).shift(1)
    )

    condicion = (
        (ind["es_dia_senal"] > 0)
        & (ind["calma"] > 0)
        & (ind["no_euforia"] > 0)
        & es_primer_barra_dia
    )

    valid = ind["atr"].notna() & ind["atr_media"].notna() & ind["ret_sesion_previa"].notna()
    entries = (condicion & valid).fillna(False)

    idx_pos = pd.Series(np.arange(len(df)), index=df.index)
    entry_positions = idx_pos[entries.values]

    exits = pd.Series(False, index=df.index)
    n = len(df)
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits