import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_rollover": (18, 23, "int"),
    "atr_n": (5, 30, "int"),
    "calma_pct": (0.5, 1.2, "float"),
    "hold_bars": (3, 12, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_rollover, atr_n, calma_pct, hold_bars, stop_atr):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_mediana_100 = atr.rolling(100, min_periods=100).median()

    hora_barra = df.index.hour
    es_barra_previa_rollover = (hora_barra == (hora_rollover - 1) % 24)

    calma = atr < (atr_mediana_100 * calma_pct)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_mediana_100"] = atr_mediana_100
    out["ratio_atr_mediana"] = atr / atr_mediana_100
    out["es_barra_previa_rollover"] = es_barra_previa_rollover.astype(float)
    out["calma"] = calma.astype(float)
    return out


def generate_signals(df, hora_rollover, atr_n, calma_pct, hold_bars, stop_atr):
    ind = indicators(df, hora_rollover, atr_n, calma_pct, hold_bars, stop_atr)

    atr = ind["atr"]
    calma = ind["calma"].fillna(0).astype(bool)
    es_barra_previa_rollover = ind["es_barra_previa_rollover"].fillna(0).astype(bool)

    condiciones_validas = atr.notna() & ind["atr_mediana_100"].notna()

    entradas = es_barra_previa_rollover & calma & condiciones_validas
    entradas = entradas.fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    low = df["low"].values
    entradas_arr = entradas.values
    atr_arr = atr.values

    idx_entrada_activa = None
    stop_nivel = None
    barras_transcurridas = 0

    for i in range(n):
        if idx_entrada_activa is not None:
            barras_transcurridas += 1
            tocado_stop = low[i] < stop_nivel
            cumplido_hold = barras_transcurridas >= hold_bars
            if tocado_stop or cumplido_hold:
                salidas.iloc[i] = True
                idx_entrada_activa = None
                stop_nivel = None
                barras_transcurridas = 0
                continue

        if entradas_arr[i] and idx_entrada_activa is None:
            if np.isnan(atr_arr[i]):
                entradas.iloc[i] = False
                continue
            idx_entrada_activa = i
            stop_nivel = low[i] - stop_atr * atr_arr[i]
            barras_transcurridas = 0

    return entradas, salidas