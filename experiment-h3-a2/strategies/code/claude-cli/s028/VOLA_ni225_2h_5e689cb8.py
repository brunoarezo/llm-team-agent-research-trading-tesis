import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 30, "int"),
    "k_pico": (1.5, 3.5, "float"),
    "n_seg": (3, 12, "int"),
    "n_dec": (2, 5, "int"),
    "hold_bars": (3, 15, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_atr, k_pico, n_seg, n_dec, hold_bars):
    tr = _true_range(df)
    # ATR previo: no incluye la barra actual (evita usar el rango de la
    # propia barra para decidir si esa misma barra es un pico).
    atr_prev = tr.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()

    es_pico = tr > (k_pico * atr_prev)

    # racha de rango decreciente: número de barras consecutivas (incluyendo
    # la actual) en las que tr < tr de la barra anterior.
    tr_decrece = tr < tr.shift(1)
    racha = tr_decrece.astype(int).groupby(
        (~tr_decrece).cumsum()
    ).cumcount() + 1
    racha = racha.where(tr_decrece, 0)

    # barras transcurridas desde el último pico (0 = la propia barra de pico)
    idx = pd.Series(np.arange(len(df)), index=df.index)
    idx_pico = idx.where(es_pico)
    idx_pico_ffill = idx_pico.ffill()
    barras_desde_pico = idx - idx_pico_ffill
    # si aún no hubo ningún pico, no hay referencia válida
    barras_desde_pico = barras_desde_pico.where(idx_pico_ffill.notna(), np.nan)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_prev"] = atr_prev
    out["es_pico"] = es_pico
    out["racha_decreciente"] = racha
    out["barras_desde_pico"] = barras_desde_pico
    return out


def generate_signals(df, n_atr, k_pico, n_seg, n_dec, hold_bars):
    ind = indicators(df, n_atr, k_pico, n_seg, n_dec, hold_bars)

    tr = ind["true_range"]
    atr_prev = ind["atr_prev"]
    racha = ind["racha_decreciente"]
    barras_desde_pico = ind["barras_desde_pico"]

    condicion_racha = racha >= n_dec
    dentro_ventana = barras_desde_pico.notna() & (barras_desde_pico <= n_seg)
    rango_bajo_atr = tr < atr_prev

    señal_contraccion = condicion_racha & dentro_ventana & rango_bajo_atr

    entries = señal_contraccion.fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    tr_arr = tr.to_numpy()
    atr_arr = atr_prev.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            reexpansion = (
                not np.isnan(tr_arr[i])
                and not np.isnan(atr_arr[i])
                and tr_arr[i] > atr_arr[i]
            )
            tiempo_cumplido = barras_en_posicion >= hold_bars
            if reexpansion or tiempo_cumplido:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits