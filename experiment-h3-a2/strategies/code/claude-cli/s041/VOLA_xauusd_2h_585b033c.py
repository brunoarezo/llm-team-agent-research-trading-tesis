import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_vol": (1.2, 3.5, "float"),
    "tercio": (0.20, 0.45, "float"),
    "h_barras": (3, 20, "int"),
}


def indicators(df, n_atr, k_vol, tercio, h_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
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

    rango = high - low
    rango_safe = rango.replace(0.0, np.nan)
    pos_cierre = (close - low) / rango_safe

    ret_neg = close < open_

    barra_panico = (
        (tr.shift(1) > k_vol * atr_prev.shift(1))
        & (pos_cierre.shift(1) <= tercio)
        & (ret_neg.shift(1))
    )

    no_min_mas_bajo = low >= low.shift(1)
    cierre_sube = close > close.shift(1)

    reabsorcion_confirmada = barra_panico & no_min_mas_bajo & cierre_sube

    max_panico = high.shift(1).where(barra_panico)
    min_panico = low.shift(1).where(barra_panico)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["pos_cierre_rango"] = pos_cierre
    out["barra_panico"] = barra_panico.astype(float)
    out["no_min_mas_bajo"] = no_min_mas_bajo.astype(float)
    out["cierre_sube"] = cierre_sube.astype(float)
    out["reabsorcion_confirmada"] = reabsorcion_confirmada.astype(float)
    out["max_panico"] = max_panico
    out["min_panico"] = min_panico
    return out


def generate_signals(df, n_atr, k_vol, tercio, h_barras):
    ind = indicators(df, n_atr, k_vol, tercio, h_barras)
    close = df["close"]
    n = len(df)

    entradas = ind["reabsorcion_confirmada"].fillna(0).astype(bool)
    entradas = entradas.shift(1, fill_value=False)

    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    nivel_max = np.nan
    nivel_min = np.nan

    entradas_arr = entradas.to_numpy()
    close_arr = close.to_numpy()
    max_panico_arr = ind["max_panico"].to_numpy()
    min_panico_arr = ind["min_panico"].to_numpy()
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salir = False
            if not np.isnan(nivel_max) and close_arr[i] > nivel_max:
                salir = True
            elif not np.isnan(nivel_min) and close_arr[i] < nivel_min:
                salir = True
            elif barras_en_pos >= h_barras:
                salir = True

            if salir:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                nivel_max = np.nan
                nivel_min = np.nan
                continue

        if not en_posicion and entradas_arr[i]:
            idx_ref = i - 1
            if idx_ref >= 0 and not np.isnan(max_panico_arr[idx_ref]):
                nivel_max = max_panico_arr[idx_ref]
                nivel_min = min_panico_arr[idx_ref]
                en_posicion = True
                barras_en_pos = 0
            else:
                entradas_arr[i] = False

    entradas = pd.Series(entradas_arr, index=df.index)
    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas