import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (2, 8, "int"),
    "pos_umbral": (0.2, 0.5, "float"),
    "exp_mult": (1.0, 2.5, "float"),
    "tr_period": (20, 80, "int"),
    "max_bars": (3, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_seq, pos_umbral, exp_mult, tr_period, max_bars):
    rango = (df["high"] - df["low"]).replace(0, np.nan)
    posicion_en_rango = (df["close"] - df["low"]) / rango
    posicion_en_rango = posicion_en_rango.fillna(0.5)

    true_range = _true_range(df)
    media_tr = true_range.rolling(tr_period, min_periods=tr_period).mean().shift(1)

    pegado_al_minimo = posicion_en_rango < pos_umbral
    secuencia_pegada = (
        pegado_al_minimo.rolling(n_seq, min_periods=n_seq)
        .sum()
        .eq(n_seq)
    )

    expansion_rango = true_range > (exp_mult * media_tr)

    out = pd.DataFrame(index=df.index)
    out["posicion_en_rango"] = posicion_en_rango
    out["true_range"] = true_range
    out["media_tr"] = media_tr
    out["secuencia_pegada"] = secuencia_pegada
    out["expansion_rango"] = expansion_rango
    return out


def generate_signals(df, n_seq, pos_umbral, exp_mult, tr_period, max_bars):
    ind = indicators(df, n_seq, pos_umbral, exp_mult, tr_period, max_bars)

    entries = (ind["secuencia_pegada"] & ind["expansion_rango"]).fillna(False)

    normalizacion = ind["posicion_en_rango"] > 0.5

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_pos = 0

    entries_arr = entries.to_numpy()
    normalizacion_arr = normalizacion.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if normalizacion_arr[i] or barras_en_pos >= max_bars:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
        if not en_posicion and entries_arr[i] and not exits_arr[i]:
            en_posicion = True
            barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits