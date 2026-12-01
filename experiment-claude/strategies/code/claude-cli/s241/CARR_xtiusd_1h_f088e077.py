import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lenta": (30, 200, "int"),
    "n_pendiente": (5, 40, "int"),
    "n_atr": (5, 30, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "hold_bars": (1, 6, "int"),
}

HORA_ENTRADA = 17  # hora (UTC del broker) del tramo que contiene el ajuste de rollover


def indicators(df, n_lenta, n_pendiente, n_atr, mult_vol, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_lenta = close.rolling(n_lenta, min_periods=n_lenta).mean()
    sma_lenta_pasada = sma_lenta.shift(n_pendiente)
    pendiente_sma = sma_lenta - sma_lenta_pasada

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    atr_prev = atr.shift(1)
    tr_prev = tr.shift(1)

    umbral_vol = mult_vol * atr_prev
    filtro_vol_ok = tr_prev <= umbral_vol

    hora = df.index.hour
    en_tramo_entrada = pd.Series(hora == HORA_ENTRADA, index=df.index)

    backwardation_persistente = sma_lenta > sma_lenta_pasada

    out = pd.DataFrame(
        {
            "sma_lenta": sma_lenta,
            "sma_lenta_pasada": sma_lenta_pasada,
            "pendiente_sma": pendiente_sma,
            "tr_prev": tr_prev,
            "atr_prev": atr_prev,
            "umbral_vol": umbral_vol,
            "filtro_vol_ok": filtro_vol_ok.astype(float),
            "en_tramo_entrada": en_tramo_entrada.astype(float),
            "backwardation_persistente": backwardation_persistente.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_lenta, n_pendiente, n_atr, mult_vol, hold_bars):
    ind = indicators(df, n_lenta, n_pendiente, n_atr, mult_vol, hold_bars)

    condicion_entrada = (
        ind["backwardation_persistente"].astype(bool)
        & ind["filtro_vol_ok"].astype(bool)
        & ind["en_tramo_entrada"].astype(bool)
    )

    valido = (
        ind["sma_lenta"].notna()
        & ind["sma_lenta_pasada"].notna()
        & ind["tr_prev"].notna()
        & ind["atr_prev"].notna()
    )

    entries = (condicion_entrada & valido).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits