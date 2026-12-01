import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 30, "int"),
    "ventana_reclaim": (3, 12, "int"),
    "min_desplazamiento_atr": (1.0, 2.0, "float"),
    "salida_atr": (1.5, 3.0, "float"),
}


def _atr(df, n_canal):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n_canal, min_periods=n_canal).mean()


def indicators(df, n_canal, ventana_reclaim, min_desplazamiento_atr, salida_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr = _atr(df, n_canal)

    # Máximo y mínimo de las n_canal barras ANTERIORES (excluye la barra actual)
    canal_max_prev = high.shift(1).rolling(n_canal, min_periods=n_canal).max()
    canal_min_prev = low.shift(1).rolling(n_canal, min_periods=n_canal).min()

    # Nuevo mínimo de n_canal barras: el mínimo actual rompe el mínimo de las
    # n_canal barras previas (barrido de stops).
    barrido = low < canal_min_prev

    # Mínimo que originó el barrido, si lo hubo en esta barra
    nivel_barrido = low.where(barrido)

    # Para cada barra, el barrido más reciente (y su nivel) dentro de las
    # ventana_reclaim barras anteriores (sin incluir la barra actual).
    barrido_prev = barrido.shift(1)
    nivel_barrido_prev = nivel_barrido.shift(1)

    hubo_barrido_reciente = (
        barrido_prev.rolling(ventana_reclaim, min_periods=1).max().astype(bool)
    )

    # Nivel del barrido más reciente dentro de la ventana: tomamos el último
    # valor no-nulo de nivel_barrido_prev dentro de la ventana usando ffill
    # acotado por la ventana.
    nivel_barrido_ffill = nivel_barrido_prev.ffill()
    barras_desde_barrido = (
        (~nivel_barrido_prev.isna())
        .astype(int)
        .groupby((~nivel_barrido_prev.isna()).cumsum())
        .cumcount()
    )
    # Si el último barrido quedó fuera de la ventana_reclaim, invalidamos el nivel
    nivel_barrido_valido = nivel_barrido_ffill.where(
        barras_desde_barrido < ventana_reclaim
    )

    desplazamiento_atr = (close - nivel_barrido_valido) / atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "canal_max_prev": canal_max_prev,
            "canal_min_prev": canal_min_prev,
            "barrido": barrido.astype(float),
            "hubo_barrido_reciente": hubo_barrido_reciente.astype(float),
            "nivel_barrido_valido": nivel_barrido_valido,
            "desplazamiento_atr": desplazamiento_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_canal, ventana_reclaim, min_desplazamiento_atr, salida_atr):
    ind = indicators(df, n_canal, ventana_reclaim, min_desplazamiento_atr, salida_atr)
    close = df["close"]

    reclaim = close > ind["canal_max_prev"]
    barrido_reciente = ind["hubo_barrido_reciente"].fillna(0) > 0.5
    desplazamiento_ok = ind["desplazamiento_atr"] >= min_desplazamiento_atr

    entries = (
        reclaim
        & barrido_reciente
        & desplazamiento_ok
        & ind["canal_max_prev"].notna()
        & ind["nivel_barrido_valido"].notna()
    ).fillna(False)

    nivel_barrido_entrada = ind["nivel_barrido_valido"].where(entries).ffill()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    max_desde_entrada = -np.inf
    nivel_invalidacion = -np.inf

    close_vals = close.values
    atr_vals = ind["atr"].values
    entries_vals = entries.values
    nivel_barrido_entrada_vals = nivel_barrido_entrada.values

    exit_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            if close_vals[i] > max_desde_entrada:
                max_desde_entrada = close_vals[i]

            atr_actual = atr_vals[i]
            stop_rastreo = (
                max_desde_entrada - salida_atr * atr_actual
                if not np.isnan(atr_actual)
                else -np.inf
            )

            if close_vals[i] < stop_rastreo or close_vals[i] < nivel_invalidacion:
                exit_arr[i] = True
                en_posicion = False
                max_desde_entrada = -np.inf
                nivel_invalidacion = -np.inf
                continue

        if (not en_posicion) and entries_vals[i]:
            en_posicion = True
            max_desde_entrada = close_vals[i]
            nivel_inv = nivel_barrido_entrada_vals[i]
            nivel_invalidacion = (
                nivel_inv if not np.isnan(nivel_inv) else -np.inf
            )

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits