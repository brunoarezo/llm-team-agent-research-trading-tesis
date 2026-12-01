import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_corte": (4, 10, "int"),
    "n_bloque": (4, 10, "int"),
    "n_atr": (10, 30, "int"),
    "k_desplazamiento": (0.5, 2.5, "float"),
    "hold_bars": (4, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_corte, n_bloque, n_atr, k_desplazamiento, hold_bars):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    close_bloque_antes = close.shift(n_bloque)
    desplazamiento = close - close_bloque_antes
    desplazamiento_norm = desplazamiento / atr.replace(0, np.nan)

    hora = pd.Series(df.index.hour, index=df.index)
    es_hora_corte = (hora == (hora_corte % 24))

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["desplazamiento"] = desplazamiento
    out["desplazamiento_norm"] = desplazamiento_norm
    out["es_hora_corte"] = es_hora_corte.astype(float)
    out["close_bloque_antes"] = close_bloque_antes
    return out


def generate_signals(df, hora_corte, n_bloque, n_atr, k_desplazamiento, hold_bars):
    ind = indicators(df, hora_corte, n_bloque, n_atr, k_desplazamiento, hold_bars)

    entries_cond = (
        ind["es_hora_corte"].astype(bool)
        & (ind["desplazamiento_norm"] < -k_desplazamiento)
        & ind["desplazamiento_norm"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    close_bloque_antes = ind["close_bloque_antes"].to_numpy()
    entries_cond_arr = entries_cond.to_numpy()

    en_posicion = False
    barras_en_posicion = 0
    nivel_recuperacion = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            recupero_precio = (not np.isnan(nivel_recuperacion)) and (close[i] >= nivel_recuperacion)
            venc_tiempo = barras_en_posicion >= hold_bars
            if recupero_precio or venc_tiempo:
                exits.iat[i] = True
                en_posicion = False
                nivel_recuperacion = np.nan
                barras_en_posicion = 0
            continue

        if entries_cond_arr[i]:
            nivel_ref = close_bloque_antes[i]
            if not np.isnan(nivel_ref):
                entries.iat[i] = True
                en_posicion = True
                barras_en_posicion = 0
                nivel_recuperacion = nivel_ref

    return entries, exits