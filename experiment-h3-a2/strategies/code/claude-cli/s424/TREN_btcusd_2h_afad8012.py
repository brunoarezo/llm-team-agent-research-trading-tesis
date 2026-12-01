import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_largo": (40, 220, "int"),
    "mom_barras": (8, 60, "int"),
    "z_entrada": (0.2, 1.3, "float"),
    "atr_barras": (14, 90, "int"),
    "atr_stop": (1.5, 5.0, "float"),
}


def _atr(high, low, close, atr_barras):
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_barras, min_periods=atr_barras).mean()
    return atr


def indicators(df, ma_largo, mom_barras, z_entrada, atr_barras, atr_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_largo_serie = close.rolling(window=ma_largo, min_periods=ma_largo).mean()
    atr = _atr(high, low, close, atr_barras)

    desplazamiento = close - close.shift(mom_barras)
    denom = atr * np.sqrt(float(mom_barras))
    z = desplazamiento / denom.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ma_largo"] = ma_largo_serie
    out["atr"] = atr
    out["z_momentum"] = z
    out["umbral_z"] = float(z_entrada)
    out["atr_stop_mult"] = float(atr_stop)
    return out


def generate_signals(df, ma_largo, mom_barras, z_entrada, atr_barras, atr_stop):
    close = df["close"]

    ind = indicators(df, ma_largo, mom_barras, z_entrada, atr_barras, atr_stop)
    ma_largo_serie = ind["ma_largo"]
    atr = ind["atr"]
    z = ind["z_momentum"]

    # Condiciones evaluadas con la barra anterior cerrada (sin look-ahead).
    close_prev = close.shift(1)
    ma_prev = ma_largo_serie.shift(1)
    z_prev = z.shift(1)
    atr_prev = atr.shift(1)

    cond_regimen = close_prev > ma_prev
    cond_momentum = z_prev > z_entrada

    entries_raw = cond_regimen & cond_momentum
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    pico_cierre = np.nan

    close_vals = close.values
    close_prev_vals = close_prev.values
    ma_prev_vals = ma_prev.values
    atr_prev_vals = atr_prev.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if en_posicion:
            c_actual = close_vals[i]
            if not np.isnan(c_actual):
                if np.isnan(pico_cierre):
                    pico_cierre = c_actual
                else:
                    pico_cierre = max(pico_cierre, c_actual)

            atr_ref = atr_prev_vals[i]
            ma_ref = ma_prev_vals[i]
            c_prev = close_prev_vals[i]

            salida = False
            if not np.isnan(atr_ref) and not np.isnan(pico_cierre):
                stop_chandelier = pico_cierre - atr_stop * atr_ref
                if not np.isnan(c_prev) and c_prev < stop_chandelier:
                    salida = True
            if not salida and not np.isnan(ma_ref) and not np.isnan(c_prev):
                if c_prev < ma_ref:
                    salida = True

            if salida:
                exits.iloc[i] = True
                en_posicion = False
                pico_cierre = np.nan
        else:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                pico_cierre = np.nan

    return entries, exits