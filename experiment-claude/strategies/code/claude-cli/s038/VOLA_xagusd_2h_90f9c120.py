import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 40, "int"),
    "k_pico": (1.5, 4.0, "float"),
    "n_espera": (2, 12, "int"),
    "hold_bars": (3, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_atr, k_pico, n_espera, hold_bars):
    tr = _true_range(df)
    # rango verdadero medio de n_atr barras, sin usar la barra actual
    # (se calcula sobre el pasado hasta la barra anterior para no filtrar
    # la propia barra de pico dentro de su promedio de referencia)
    atr_prev = tr.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()

    rango_barra = df["high"] - df["low"]
    rango_barra_safe = rango_barra.replace(0, np.nan)
    pos_cierre = (df["close"] - df["low"]) / rango_barra_safe

    es_pico = (tr > k_pico * atr_prev) & (pos_cierre <= 1.0 / 3.0)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_prev"] = atr_prev
    out["pos_cierre"] = pos_cierre
    out["es_pico"] = es_pico.astype(float)
    out["maximo_pico"] = df["high"].where(es_pico)
    return out


def generate_signals(df, n_atr, k_pico, n_espera, hold_bars):
    ind = indicators(df, n_atr, k_pico, n_espera, hold_bars)
    tr = ind["true_range"]
    atr_prev = ind["atr_prev"]
    es_pico = ind["es_pico"] > 0.5
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    tr_vals = tr.values
    atr_prev_vals = atr_prev.values
    es_pico_vals = es_pico.values

    en_posicion = False
    barra_entrada = -1
    max_pico_actual = np.nan

    i = 0
    while i < n:
        if not en_posicion:
            if es_pico_vals[i] and not np.isnan(atr_prev_vals[i]):
                max_pico = high[i]
                limite = min(i + n_espera, n - 1)
                j = i + 1
                entrada_hecha = False
                while j <= limite:
                    if np.isnan(atr_prev_vals[j]):
                        j += 1
                        continue
                    contraccion = tr_vals[j] < atr_prev_vals[j]
                    cierre_sube = close[j] > close[j - 1]
                    if contraccion and cierre_sube:
                        entries.iloc[j] = True
                        en_posicion = True
                        barra_entrada = j
                        max_pico_actual = max_pico
                        entrada_hecha = True
                        i = j
                        break
                    j += 1
                if not entrada_hecha:
                    i += 1
                else:
                    i += 1
            else:
                i += 1
        else:
            limite_salida = min(barra_entrada + hold_bars, n - 1)
            if close[i] > max_pico_actual or i >= limite_salida:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                max_pico_actual = np.nan
            i += 1

    return entries, exits