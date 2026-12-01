import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (6, 16, "int"),
    "retorno_max": (-0.0005, 0.002, "float"),
    "atr_pctl_min": (0.10, 0.40, "float"),
    "hold_bars": (2, 12, "int"),
    "tp_atr": (0.5, 3.0, "float"),
}


def _atr(df, periodo=20):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, hora_entrada, retorno_max, atr_pctl_min, hold_bars, tp_atr):
    atr = _atr(df, 20)
    atr_rank = atr.rolling(500, min_periods=50).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    dia = df.index.dayofweek  # 1=martes,2=miercoles,3=jueves
    hora = df.index.hour

    dia_actual = pd.Series(dia, index=df.index)
    grupo_dia = (dia_actual.diff() != 0).cumsum()

    ret_barra = df["close"].pct_change()
    ret_acum_dia = ret_barra.groupby(grupo_dia).cumsum().shift(1)
    ret_acum_dia = ret_acum_dia.fillna(0.0)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_rank"] = atr_rank
    out["ret_acum_dia"] = ret_acum_dia
    out["dia_semana"] = dia
    out["hora"] = hora
    return out


def generate_signals(df, hora_entrada, retorno_max, atr_pctl_min, hold_bars, tp_atr):
    ind = indicators(df, hora_entrada, retorno_max, atr_pctl_min, hold_bars, tp_atr)

    es_dia_valido = ind["dia_semana"].isin([1, 2, 3])
    es_hora_entrada = ind["hora"] == hora_entrada
    ret_ok = ind["ret_acum_dia"] <= retorno_max
    atr_ok = ind["atr_rank"] >= atr_pctl_min

    entries = es_dia_valido & es_hora_entrada & ret_ok & atr_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()

    for i in entry_idx:
        atr_entrada = atr_vals[i]
        if not np.isfinite(atr_entrada) or atr_entrada <= 0:
            exit_i = min(i + hold_bars, n - 1)
            exits.iloc[exit_i] = True
            continue

        precio_entrada = close[i]
        limite = min(i + hold_bars, n - 1)
        exit_i = limite
        for j in range(i + 1, limite + 1):
            ret_pos = (close[j] - precio_entrada) / precio_entrada
            if ret_pos >= tp_atr * (atr_entrada / precio_entrada):
                exit_i = j
                break
        exits.iloc[exit_i] = True

    return entries, exits