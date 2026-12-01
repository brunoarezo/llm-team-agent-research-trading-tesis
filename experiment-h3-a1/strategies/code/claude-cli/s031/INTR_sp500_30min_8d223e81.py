import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.0005, 0.006, "float"),
    "ratio_vol": (1.0, 3.0, "float"),
    "n_ref": (5, 40, "int"),
    "hold_barras": (2, 20, "int"),
    "pos_rango": (0.5, 0.9, "float"),
}


def _barra_apertura_info(df, n_ref):
    """Calcula, solo con información ya conocida en cada barra, cuáles barras
    son la primera de su sesión (barra de apertura) y las métricas asociadas
    a esa barra: retorno, posición dentro del rango y la media de volumen de
    esa misma hora en las n_ref sesiones previas (sin incluir la actual)."""
    dia = pd.Series(df.index.normalize(), index=df.index)
    es_apertura = dia.ne(dia.shift(1))

    rango = df["high"] - df["low"]
    rango_seguro = rango.where(rango > 0)
    pos_en_rango = (df["close"] - df["low"]) / rango_seguro
    ret_apertura = (df["close"] - df["open"]) / df["open"]

    vol_apertura = df["volume"].where(es_apertura)
    vol_apertura_valido = vol_apertura.dropna()
    media_ref = (
        vol_apertura_valido.rolling(window=n_ref, min_periods=n_ref)
        .mean()
        .shift(1)
    )
    media_ref_full = media_ref.reindex(df.index)

    return es_apertura, pos_en_rango, ret_apertura, media_ref_full


def indicators(df, umbral_ret, ratio_vol, n_ref, hold_barras, pos_rango):
    es_apertura, pos_en_rango, ret_apertura, media_ref_full = _barra_apertura_info(
        df, n_ref
    )

    vol_ratio = df["volume"] / media_ref_full
    low_referencia = df["low"].where(es_apertura)

    out = pd.DataFrame(index=df.index)
    out["es_barra_apertura"] = es_apertura.astype(int)
    out["ret_apertura"] = ret_apertura.where(es_apertura)
    out["pos_en_rango_apertura"] = pos_en_rango.where(es_apertura)
    out["vol_ratio_apertura"] = vol_ratio.where(es_apertura)
    out["low_referencia"] = low_referencia
    return out


def generate_signals(df, umbral_ret, ratio_vol, n_ref, hold_barras, pos_rango):
    es_apertura, pos_en_rango, ret_apertura, media_ref_full = _barra_apertura_info(
        df, n_ref
    )

    cond_pos = (pos_en_rango >= pos_rango).fillna(False)
    cond_ret = (ret_apertura > umbral_ret).fillna(False)
    cond_vol = (df["volume"] > (ratio_vol * media_ref_full)).fillna(False)

    señal_apertura = es_apertura & cond_pos & cond_ret & cond_vol
    entries = señal_apertura.shift(1, fill_value=False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    low_vals = df["low"].to_numpy()
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        ref_low = low_vals[pos - 1] if pos > 0 else low_vals[pos]
        limite = min(pos + hold_barras, n - 1)
        salida_temprana = None
        for j in range(pos, limite + 1):
            if low_vals[j] < ref_low:
                salida_temprana = j
                break
        exit_pos = salida_temprana if salida_temprana is not None else limite
        exits.iloc[exit_pos] = True

    return entries, exits