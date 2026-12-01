import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "skip_apertura": (1, 10, "int"),
    "hold_max": (5, 60, "int"),
}


def _build(df_a, df_b, ventana, z_entrada, z_salida, skip_apertura, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    s = np.log(close_a) - np.log(close_b)

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["day"] = idx.normalize()

    # posicion de la barra dentro del dia y numero de barras de esa sesion
    out["bar_in_day"] = out.groupby("day").cumcount()
    out["n_bars_day"] = out.groupby("day")["s"].transform("size")

    # ancla diaria: media acumulada de s SOLO con barras previas ya cerradas del mismo dia
    # (shift(1) dentro del grupo => nunca usa la barra actual ni barras futuras)
    out["d"] = out.groupby("day")["s"].transform(lambda x: x.expanding().mean().shift(1))

    # residuo respecto al ancla del dia (elimina la deriva estructural del spread)
    out["r"] = out["s"] - out["d"]

    # escala: volatilidad del residuo sobre las ultimas `ventana` barras cerradas (sin mirar adelante)
    min_p = max(10, ventana // 4)
    out["e"] = out["r"].rolling(window=ventana, min_periods=min_p).std()

    out["x"] = out["r"] / out["e"]

    min_barras_dia = skip_apertura + 2

    out["es_ultima_barra_sesion"] = out["bar_in_day"] == (out["n_bars_day"] - 1)

    out["es_valida"] = (
        (out["bar_in_day"] >= skip_apertura)
        & (out["bar_in_day"] <= out["n_bars_day"] - 2)  # al menos 1 barra antes de la ultima
        & ((out["bar_in_day"] + 1) >= min_barras_dia)
        & out["d"].notna()
        & out["e"].notna()
        & (out["e"] > 1e-12)
        & out["x"].notna()
    )

    return out


def indicators(df_a, df_b, ventana, z_entrada, z_salida, skip_apertura, hold_max):
    out = _build(df_a, df_b, ventana, z_entrada, z_salida, skip_apertura, hold_max)
    return out[
        ["s", "d", "e", "r", "x", "bar_in_day", "n_bars_day", "es_valida", "es_ultima_barra_sesion"]
    ]


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, skip_apertura, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, skip_apertura, hold_max)

    x = ind["x"]
    valid = ind["es_valida"].fillna(False)
    ultima_barra = ind["es_ultima_barra_sesion"].fillna(False)

    # spread barato -> largo spread (compra qqq, vende ndx)
    entradas_largo = (valid & (x < -z_entrada)).fillna(False)
    # spread caro -> corto spread (vende qqq, compra ndx)
    entradas_corto = (valid & (x > z_entrada)).fillna(False)

    # backstop temporal: cerrar `hold_max` barras despues de cada entrada
    hold_exit_largo = entradas_largo.shift(hold_max).fillna(False).astype(bool)
    hold_exit_corto = entradas_corto.shift(hold_max).fillna(False).astype(bool)

    # reversion hacia la banda de salida
    reversion_largo = x.notna() & (x > -z_salida)
    reversion_corto = x.notna() & (x < z_salida)

    salidas_largo = (reversion_largo | hold_exit_largo | ultima_barra).fillna(False)
    salidas_corto = (reversion_corto | hold_exit_corto | ultima_barra).fillna(False)

    # exclusividad estricta entre las cuatro series
    entradas_largo = entradas_largo.astype(bool)
    entradas_corto = (entradas_corto & ~entradas_largo).astype(bool)
    salidas_largo = (salidas_largo & ~entradas_largo & ~entradas_corto).astype(bool)
    salidas_corto = (salidas_corto & ~entradas_largo & ~entradas_corto & ~salidas_largo).astype(bool)

    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto