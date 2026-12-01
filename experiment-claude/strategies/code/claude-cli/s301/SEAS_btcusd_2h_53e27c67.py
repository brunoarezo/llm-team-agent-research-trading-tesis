import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "umbral_ret": (0.2, 3.0, "float"),
    "hold_bars": (4, 24, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "hora_entrada": (18, 23, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, atr_n, umbral_ret, hold_bars, tp_atr, hora_entrada):
    close = df["close"]
    atr = _atr(df, atr_n)

    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... domingo=6
    hour = idx.hour

    # Última barra del domingo a hora_entrada (o la barra horaria más
    # cercana disponible, sin mirar al futuro): domingo=6
    es_barra_entrada = (dow == 6) & (hour == hora_entrada)

    # Cierre de referencia: último cierre del viernes antes del fin de
    # semana. Buscamos, para cada barra, el cierre de la última barra
    # cuyo día de semana es viernes (4) y que ya cerró (shift(1) evita
    # usar la barra actual).
    close_prev = close.shift(1)
    es_viernes_cierre = (dow == 4)
    viernes_close = close_prev.where(es_viernes_cierre)
    viernes_close_ffill = viernes_close.ffill()

    ret_finde = (close_prev - viernes_close_ffill) / viernes_close_ffill

    atr_norm = atr / close_prev

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_finde"] = ret_finde
    out["atr_norm"] = atr_norm
    out["umbral_dinamico"] = -umbral_ret * atr_norm
    out["es_barra_entrada"] = es_barra_entrada.astype(float)
    return out


def generate_signals(df, atr_n, umbral_ret, hold_bars, tp_atr, hora_entrada):
    close = df["close"]
    ind = indicators(df, atr_n, umbral_ret, hold_bars, tp_atr, hora_entrada)

    ret_finde = ind["ret_finde"]
    umbral_dinamico = ind["umbral_dinamico"]
    es_barra_entrada = ind["es_barra_entrada"].astype(bool)

    condicion_debilidad = ret_finde < umbral_dinamico
    entries = es_barra_entrada & condicion_debilidad & ret_finde.notna()

    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)

    for pos in entry_positions:
        entry_price = close.iloc[pos]
        limite = min(pos + hold_bars, n - 1)

        salida_idx = limite
        for j in range(pos + 1, limite + 1):
            ret_trade = (close.iloc[j] - entry_price) / entry_price
            if ret_trade >= tp_atr * ind["atr_norm"].iloc[pos]:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    return entries, exits