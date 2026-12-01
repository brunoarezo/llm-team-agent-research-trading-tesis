import pandas as pd
import numpy as np

PARAM_SPACE = {
    "long_n": (350, 750, "int"),
    "fast_n": (3, 15, "int"),
    "entry_z": (1.2, 3.0, "float"),
    "exit_z": (0.2, 1.0, "float"),
    "speed_frac": (0.4, 0.9, "float"),
}


def _compute(df_a, df_b, long_n, fast_n, entry_z, exit_z, speed_frac):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)

    min_p = max(2, long_n // 3)
    ancla = ratio.rolling(long_n, min_periods=min_p).mean()
    std = ratio.rolling(long_n, min_periods=min_p).std()

    z = (ratio - ancla) / std.replace(0.0, np.nan)

    desviacion_total = ratio - ancla

    ratio_fast_prev = ratio.shift(fast_n)
    cambio_rapido = ratio - ratio_fast_prev

    # Fracción que aporta el movimiento reciente (fast_n barras) a la
    # desviación total respecto al ancla. Se compara en valor absoluto y se
    # exige que ambos compartan signo (misma dirección) para calificar como
    # dislocación reciente y no como reversión de una deriva antigua.
    same_dir = np.sign(cambio_rapido) == np.sign(desviacion_total)
    denom = desviacion_total.abs().replace(0.0, np.nan)
    frac_rapida = np.where(same_dir, (cambio_rapido.abs() / denom), 0.0)
    frac_rapida = pd.Series(frac_rapida, index=ratio.index)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["ancla"] = ancla
    out["std"] = std
    out["z"] = z
    out["desviacion_total"] = desviacion_total
    out["cambio_rapido"] = cambio_rapido
    out["frac_rapida"] = frac_rapida
    return out


def indicators(df_a, df_b, long_n, fast_n, entry_z, exit_z, speed_frac):
    return _compute(df_a, df_b, long_n, fast_n, entry_z, exit_z, speed_frac)


def generate_signals(df_a, df_b, long_n, fast_n, entry_z, exit_z, speed_frac):
    ind = _compute(df_a, df_b, long_n, fast_n, entry_z, exit_z, speed_frac)

    z = ind["z"]
    frac_rapida = ind["frac_rapida"]

    valid = z.notna() & frac_rapida.notna()

    dislocacion_rapida = frac_rapida >= speed_frac

    barato = valid & dislocacion_rapida & (z < -entry_z)
    caro = valid & dislocacion_rapida & (z > entry_z)

    entradas_largo = barato & ~caro
    entradas_corto = caro & ~barato

    salidas_por_z_largo = valid & (z > -exit_z)
    salidas_por_z_corto = valid & (z < exit_z)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_por_z_largo.fillna(False)
    salidas_corto = salidas_por_z_corto.fillna(False)

    # Exclusividad estricta entre las cuatro señales en la misma barra.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto