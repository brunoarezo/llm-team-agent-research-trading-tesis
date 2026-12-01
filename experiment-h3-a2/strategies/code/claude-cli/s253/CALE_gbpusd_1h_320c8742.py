import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_corte": (18, 23, "int"),
    "hora_salida": (5, 10, "int"),
    "k_atr": (0.2, 2.5, "float"),
    "n_atr": (5, 40, "int"),
    "hold_max": (4, 16, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, hora_corte, hora_salida, k_atr, n_atr, hold_max):
    ret_barra = df["close"] - df["open"]
    atr = _atr(df, n_atr)
    ratio = ret_barra / atr.replace(0, np.nan)

    idx = df.index
    es_corte = (idx.hour == int(hora_corte))
    dia_semana = idx.dayofweek  # 0=lunes ... 6=domingo, hora del corte

    out = pd.DataFrame(index=df.index)
    out["ret_barra"] = ret_barra
    out["atr"] = atr
    out["ratio_ret_atr"] = ratio
    out["es_barra_corte"] = es_corte.astype(int)
    out["dia_semana_corte"] = dia_semana
    return out


def generate_signals(df, hora_corte, hora_salida, k_atr, n_atr, hold_max):
    idx = df.index
    n = len(df)

    ind = indicators(df, hora_corte, hora_salida, k_atr, n_atr, hold_max)
    ratio = ind["ratio_ret_atr"]

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    hora_corte = int(hora_corte)
    hora_salida = int(hora_salida)
    hold_max = int(hold_max)
    k_atr = float(k_atr)

    hours = idx.hour
    dow = idx.dayofweek  # lunes=0 ... viernes=4

    es_barra_corte = (hours == hora_corte) & (dow <= 4)

    n_atr_int = int(n_atr)

    entry_positions = []

    for i in range(n - 1):
        if not es_barra_corte[i]:
            continue
        if i < n_atr_int:
            continue
        r = ratio.iloc[i]
        if pd.isna(r):
            continue
        # retorno negativo y magnitud supera k_atr veces el ATR
        if r < 0.0 and abs(r) > k_atr:
            entry_pos = i + 1
            if entry_pos < n:
                entries.iloc[entry_pos] = True
                entry_positions.append(entry_pos)

    for entry_pos in entry_positions:
        entry_ts = idx[entry_pos]
        limite_hold = min(entry_pos + hold_max, n - 1)

        exit_pos = None
        # buscar la barra de la hora_salida del mismo dia de sesion (misma fecha calendario
        # que el dia posterior al corte, dado que el corte es de noche)
        for j in range(entry_pos, limite_hold + 1):
            if idx[j].hour == hora_salida:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = limite_hold

        exits.iloc[exit_pos] = True

    return entries, exits