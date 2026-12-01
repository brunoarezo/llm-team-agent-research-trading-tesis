import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tendencia_len": (40, 220, "int"),
    "retroceso_atr": (0.2, 1.5, "float"),
    "salida_len": (4, 20, "int"),
    "hold_max": (8, 60, "int"),
}


def _atr(df, length=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(length, min_periods=length).mean()


def indicators(df, tendencia_len, retroceso_atr, salida_len, hold_max):
    close = df["close"]
    open_ = df["open"]

    media_tendencia = close.rolling(tendencia_len, min_periods=tendencia_len).mean()
    atr14 = _atr(df, 14)

    dist_media = close - media_tendencia
    umbral_retroceso = retroceso_atr * atr14

    perforado = close < media_tendencia
    perforado_recent = perforado.rolling(2, min_periods=1).max().astype(bool)

    max_previo_salida = close.shift(1).rolling(salida_len, min_periods=salida_len).max()

    out = pd.DataFrame(index=df.index)
    out["media_tendencia"] = media_tendencia
    out["atr14"] = atr14
    out["dist_media"] = dist_media
    out["umbral_retroceso"] = umbral_retroceso
    out["perforado_recent"] = perforado_recent.astype(float)
    out["max_previo_salida"] = max_previo_salida
    out["close_above_open"] = (close > open_).astype(float)
    return out


def generate_signals(df, tendencia_len, retroceso_atr, salida_len, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, tendencia_len, retroceso_atr, salida_len, hold_max)
    media_tendencia = ind["media_tendencia"]
    dist_media = ind["dist_media"]
    umbral_retroceso = ind["umbral_retroceso"]
    perforado_recent = ind["perforado_recent"].astype(bool)
    max_previo_salida = ind["max_previo_salida"]

    close_prev = close.shift(1)

    deriva_alcista = media_tendencia < close
    prev_above_media = close_prev > media_tendencia
    retroceso_superficial = (dist_media >= 0) & (dist_media < umbral_retroceso)
    sin_perforacion_reciente = ~perforado_recent
    reanudacion = close > open_

    valid = (
        deriva_alcista
        & prev_above_media
        & retroceso_superficial
        & sin_perforacion_reciente
        & reanudacion
        & media_tendencia.notna()
        & umbral_retroceso.notna()
    )

    entries = valid.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    media_vals = media_tendencia.to_numpy()
    max_salida_vals = max_previo_salida.to_numpy()

    in_position = False
    pos_entry_i = -1
    target_level = np.nan

    for i in range(n):
        if not in_position and entries.iat[i]:
            in_position = True
            pos_entry_i = i
            target_level = max_salida_vals[i]
            continue

        if in_position:
            bars_held = i - pos_entry_i
            cond_a = (not np.isnan(target_level)) and close_vals[i] > target_level
            cond_b = (not np.isnan(media_vals[i])) and close_vals[i] < media_vals[i]
            cond_c = bars_held >= hold_max

            if cond_a or cond_b or cond_c:
                exits.iat[i] = True
                in_position = False
                pos_entry_i = -1
                target_level = np.nan

    return entries, exits