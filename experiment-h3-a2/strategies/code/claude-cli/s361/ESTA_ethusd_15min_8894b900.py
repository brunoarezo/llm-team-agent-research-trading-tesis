import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 6, "int"),
    "n_retroceso": (2, 12, "int"),
    "n_vol": (10, 60, "int"),
    "hold_bars": (4, 12, "int"),
}


def indicators(df, hora_entrada, n_retroceso, n_vol, hold_bars):
    close = df["close"]
    volume = df["volume"]

    hora_utc = df.index.hour

    ret_acumulado = close.pct_change(n_retroceso)

    vol_media = volume.rolling(n_vol, min_periods=n_vol).mean()
    vol_ratio = volume / vol_media

    out = pd.DataFrame(index=df.index)
    out["hora_utc"] = hora_utc
    out["ret_acumulado"] = ret_acumulado
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio

    return out


def generate_signals(df, hora_entrada, n_retroceso, n_vol, hold_bars):
    ind = indicators(df, hora_entrada, n_retroceso, n_vol, hold_bars)

    es_hora_objetivo = ind["hora_utc"] == hora_entrada
    desequilibrio_vendedor = ind["ret_acumulado"] < 0
    flujo_real = ind["vol_ratio"] > 1.0

    entries = es_hora_objetivo & desequilibrio_vendedor & flujo_real
    entries = entries.fillna(False)

    n = len(df)
    exit_idx = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())

    en_posicion_hasta = -1
    entradas_validas = np.zeros(n, dtype=bool)

    for pos in entry_positions:
        if pos <= en_posicion_hasta:
            continue
        salida_pos = pos + hold_bars
        if salida_pos >= n:
            continue
        entradas_validas[pos] = True
        exit_idx[salida_pos] = True
        en_posicion_hasta = salida_pos

    entries = pd.Series(entradas_validas, index=df.index)
    exits = pd.Series(exit_idx, index=df.index)

    return entries, exits