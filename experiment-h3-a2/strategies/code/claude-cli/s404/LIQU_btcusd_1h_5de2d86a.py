import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_act": (4, 36, "int"),
    "pct_act": (0.10, 0.45, "float"),
    "n_caida": (2, 18, "int"),
    "k_atr": (0.5, 2.5, "float"),
    "hold_max": (8, 60, "int"),
}


def indicators(df, vent_act, pct_act, n_caida, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Volumen de tics acumulado en la ventana de actividad reciente
    vol_vent = volume.rolling(vent_act, min_periods=vent_act).sum()

    # Percentil móvil de 30 días (aprox. en barras horarias: 30*24) de ese volumen de ventana
    win_30d = 30 * 24
    pct_rank = vol_vent.rolling(win_30d, min_periods=win_30d).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )
    umbral_pct = vol_vent.rolling(win_30d, min_periods=win_30d).quantile(pct_act)

    # Mediana móvil de 30 días del volumen de barra individual (para la salida)
    vol_mediana_30d = volume.rolling(win_30d, min_periods=win_30d).median()

    # ATR(24)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr24 = tr.rolling(24, min_periods=24).mean()

    # Retorno acumulado de las últimas n_caida barras cerradas
    ret_acum = close / close.shift(n_caida) - 1.0

    # Concesión de precio medida en unidades de ATR relativo al precio
    atr_rel = atr24 / close.shift(n_caida)
    concesion = ret_acum / atr_rel.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["vol_vent"] = vol_vent
    out["umbral_pct_vol"] = umbral_pct
    out["pct_rank_vol"] = pct_rank
    out["vol_mediana_30d"] = vol_mediana_30d
    out["atr24"] = atr24
    out["ret_acum"] = ret_acum
    out["concesion_atr"] = concesion
    out["umbral_caida"] = -k_atr
    return out


def generate_signals(df, vent_act, pct_act, n_caida, k_atr, hold_max):
    ind = indicators(df, vent_act, pct_act, n_caida, k_atr, hold_max)

    close = df["close"]
    volume = df["volume"]

    ventana_baja_liquidez = ind["vol_vent"] < ind["umbral_pct_vol"]
    caida_significativa = ind["concesion_atr"] < -k_atr

    entries = (ventana_baja_liquidez & caida_significativa).fillna(False)

    # Salida por repoblamiento del libro: volumen de barra individual supera la mediana de 30 días
    repoblado = (volume > ind["vol_mediana_30d"]).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    repoblado_arr = repoblado.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    bars_since_entry = 0

    for i in range(n):
        if in_pos:
            bars_since_entry += 1
            if repoblado_arr[i] or bars_since_entry >= hold_max:
                exits_arr[i] = True
                in_pos = False
                bars_since_entry = 0
            continue

        if entries_arr[i]:
            in_pos = True
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits