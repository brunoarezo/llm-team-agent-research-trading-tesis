import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_comp": (5, 30, "int"),
    "n_ref": (30, 120, "int"),
    "pct_bajo": (0.15, 0.5, "float"),
    "k_atr": (1.5, 6.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_canal, n_comp, n_ref, pct_bajo, k_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # Canal de ruptura: máximo y mínimo de N barras, desplazado 1 barra
    # para no incluir la barra actual (evita look-ahead).
    canal_max = high.rolling(n_canal, min_periods=n_canal).max().shift(1)
    canal_min = low.rolling(n_comp if False else n_canal, min_periods=n_canal).min().shift(1)

    # Rango verdadero medio (ATR simple) de compresión reciente
    tr = _true_range(df)
    atr_comp = tr.rolling(n_comp, min_periods=n_comp).mean()
    atr_ref = tr.rolling(n_ref, min_periods=n_ref).mean()

    # Percentil rolling de atr_comp dentro de la ventana de referencia n_ref,
    # calculado solo con información pasada (rolling estándar, sin center).
    def _rank_last(x):
        if len(x) < 2:
            return np.nan
        last = x[-1]
        return (x < last).sum() / (len(x) - 1)

    atr_comp_percentil = atr_comp.rolling(n_ref, min_periods=n_ref).apply(
        _rank_last, raw=True
    )

    compresion_previa = atr_comp_percentil <= pct_bajo

    # Posición del cierre dentro de su propio rango de barra (tercio superior)
    rango_barra = (high - low).replace(0, np.nan)
    pos_cierre_barra = (close - low) / rango_barra

    # ATR para el trailing stop de salida (misma base que atr_comp para
    # coherencia, pero expuesto como serie independiente para diagnóstico)
    atr_trailing = tr.rolling(n_comp, min_periods=n_comp).mean()

    # Máximo alcanzado desde una entrada hipotética no puede calcularse aquí
    # sin conocer la entrada real (eso se resuelve en generate_signals de
    # forma causal, barra a barra, usando solo datos pasados).
    salida_min = low.rolling(n_canal, min_periods=n_canal).min().shift(1)

    out = pd.DataFrame(
        {
            "canal_max": canal_max,
            "canal_min": canal_min,
            "atr_comp": atr_comp,
            "atr_ref": atr_ref,
            "atr_comp_percentil": atr_comp_percentil,
            "compresion_previa": compresion_previa.astype(float),
            "pos_cierre_barra": pos_cierre_barra,
            "atr_trailing": atr_trailing,
            "salida_min": salida_min,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_canal, n_comp, n_ref, pct_bajo, k_atr):
    ind = indicators(df, n_canal, n_comp, n_ref, pct_bajo, k_atr)
    close = df["close"]

    ruptura_alcista = close > ind["canal_max"]
    cierre_fuerte = ind["pos_cierre_barra"] >= (2.0 / 3.0)
    compresion_previa = ind["compresion_previa"] > 0.5

    entradas_raw = (
        ruptura_alcista.fillna(False)
        & cierre_fuerte.fillna(False)
        & compresion_previa.fillna(False)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    max_desde_entrada = -np.inf

    canal_min_arr = ind["salida_min"].to_numpy()
    atr_arr = ind["atr_trailing"].to_numpy()
    high_arr = df["high"].to_numpy()
    close_arr = close.to_numpy()
    entradas_raw_arr = entradas_raw.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entradas_raw_arr[i]:
                en_posicion = True
                entries_arr[i] = True
                max_desde_entrada = high_arr[i]
        else:
            # Actualizar máximo alcanzado desde la entrada usando solo
            # la barra actual (dato ya disponible al cierre de la barra).
            if high_arr[i] > max_desde_entrada:
                max_desde_entrada = high_arr[i]

            salida_canal = (
                not np.isnan(canal_min_arr[i]) and close_arr[i] < canal_min_arr[i]
            )
            atr_val = atr_arr[i]
            salida_trailing = (
                not np.isnan(atr_val)
                and close_arr[i] < (max_desde_entrada - k_atr * atr_val)
            )

            if salida_canal or salida_trailing:
                exits_arr[i] = True
                en_posicion = False
                max_desde_entrada = -np.inf

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits