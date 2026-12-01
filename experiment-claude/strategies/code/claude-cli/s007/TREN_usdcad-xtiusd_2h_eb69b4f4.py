import pandas as pd

PARAM_SPACE = {
    "ventana_entrada": (60, 200, "int"),
    "ventana_salida_cad": (20, 100, "int"),
    "confirm_barras": (1, 5, "int"),
    "mom_umbral": (-0.08, -0.005, "float"),
}


def indicators(df_a, df_b, ventana_entrada, ventana_salida_cad, confirm_barras, mom_umbral):
    idx = df_a.index.intersection(df_b.index)
    a_close = df_a["close"].reindex(idx)
    b_close = df_b["close"].reindex(idx)

    a_sma_entry = a_close.rolling(ventana_entrada).mean()
    a_sma_exit = a_close.rolling(ventana_salida_cad).mean()
    b_sma_entry = b_close.rolling(ventana_entrada).mean()
    b_momentum = b_close.pct_change(ventana_entrada)
    b_above_sma = (b_close > b_sma_entry).astype(int)
    b_above_sma_count = b_above_sma.rolling(confirm_barras).sum()

    out = pd.DataFrame(
        {
            "usdcad_close": a_close,
            "usdcad_sma_entry": a_sma_entry,
            "usdcad_sma_exit": a_sma_exit,
            "xtiusd_close": b_close,
            "xtiusd_sma_entry": b_sma_entry,
            "xtiusd_momentum": b_momentum,
            "xtiusd_above_sma_count": b_above_sma_count,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana_entrada, ventana_salida_cad, confirm_barras, mom_umbral):
    ind = indicators(df_a, df_b, ventana_entrada, ventana_salida_cad, confirm_barras, mom_umbral)

    entry_cond = (
        (ind["xtiusd_close"] < ind["xtiusd_sma_entry"])
        & (ind["xtiusd_momentum"] < mom_umbral)
        & (ind["usdcad_close"] > ind["usdcad_sma_entry"])
    ).fillna(False)

    exit_cond = (
        (ind["usdcad_close"] < ind["usdcad_sma_exit"])
        | (ind["xtiusd_above_sma_count"] >= confirm_barras)
    ).fillna(False)

    entradas_largo = entry_cond & ~exit_cond
    salidas_largo = exit_cond
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto