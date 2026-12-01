import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 20, "int"),      # ventana corta: rango/actividad reciente
    "n_ref": (30, 100, "int"),      # ventana larga de referencia (siempre > n_rango)
    "c_comp": (0.3, 1.0, "float"),  # umbral de compresion del rango (ratio <= c_comp)
    "c_act": (0.3, 1.0, "float"),   # umbral de actividad reducida (ratio <= c_act)
    "c_exp": (1.0, 2.5, "float"),   # umbral de reexpansion del rango para salir
}


def indicators(df, n_rango, n_ref, c_comp, c_act, c_exp):
    eps = 1e-12

    true_range = (df["high"] - df["low"]).astype(float)

    rango_med = true_range.rolling(n_rango, min_periods=n_rango).mean()
    rango_ref = true_range.rolling(n_ref, min_periods=n_ref).mean()
    ratio_rango = rango_med / (rango_ref + eps)

    act = df["volume"].rolling(n_rango, min_periods=n_rango).mean()
    act_ref = df["volume"].rolling(n_ref, min_periods=n_ref).mean()
    ratio_act = act / (act_ref + eps)

    sma_close = df["close"].rolling(n_ref, min_periods=n_ref).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_med"] = rango_med
    out["rango_ref"] = rango_ref
    out["ratio_rango"] = ratio_rango
    out["act"] = act
    out["act_ref"] = act_ref
    out["ratio_act"] = ratio_act
    out["sma_close"] = sma_close
    return out


def generate_signals(df, n_rango, n_ref, c_comp, c_act, c_exp):
    ind = indicators(df, n_rango, n_ref, c_comp, c_act, c_exp)

    ratio_rango = ind["ratio_rango"]
    ratio_act = ind["ratio_act"]
    sma_close = ind["sma_close"]
    close = df["close"]

    # Condiciones de entrada (todas evaluadas sobre la barra ya cerrada,
    # sin usar informacion futura: solo rolling hacia atras).
    compresion = ratio_rango <= c_comp
    actividad_baja = ratio_act <= c_act
    no_desplome = close >= sma_close

    entries = (compresion & actividad_baja & no_desplome).fillna(False)

    # Salida por reexpansion del rango.
    reexpansion = (ratio_rango >= c_exp).fillna(False)

    # Salida por tiempo maximo en posicion, ligada a n_rango (no es un
    # parametro libre adicional): hold_max = 4 * n_rango barras.
    hold_max = 4 * n_rango
    n = len(df)
    idx_arr = np.arange(n)
    entry_positions = np.where(entries.to_numpy(), idx_arr, np.nan)
    last_entry_idx = pd.Series(entry_positions, index=df.index).ffill()
    bars_since_entry = idx_arr - last_entry_idx.to_numpy()
    tiempo_agotado = pd.Series(
        np.where(np.isnan(last_entry_idx.to_numpy()), False, bars_since_entry >= hold_max),
        index=df.index,
    )

    exits = (reexpansion | tiempo_agotado).fillna(False)

    return entries, exits