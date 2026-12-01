import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tend": (10, 60, "int"),
    "n_act": (3, 12, "int"),
    "n_ref": (15, 60, "int"),
    "umbral_estres": (0.6, 2.0, "float"),
    "n_salida": (5, 30, "int"),
}


def indicators(df, n_tend, n_act, n_ref, umbral_estres, n_salida):
    close = df["close"]
    volume = df["volume"]

    # Nivel de ruptura alcista: máximo de las n_tend barras CERRADAS anteriores
    # (shift(1) excluye la barra actual antes de aplicar el rolling).
    breakout_level = close.shift(1).rolling(window=n_tend, min_periods=n_tend).max()

    # Nivel de ruptura bajista para la salida por tendencia: mínimo de las
    # n_salida barras cerradas anteriores.
    exit_level = close.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    # Actividad de tics reciente vs. su norma (ambas sobre barras ya cerradas,
    # incluida la actual porque df solo contiene barras cerradas).
    vol_median_act = volume.rolling(window=n_act, min_periods=n_act).median()
    vol_median_ref = volume.rolling(window=n_ref, min_periods=n_ref).median()

    # Umbral de estrés materializado como serie continua para poder comparar
    # sin recalcular nada distinto en generate_signals.
    umbral_serie = vol_median_ref * umbral_estres
    vol_ratio = vol_median_act / vol_median_ref

    out = pd.DataFrame(index=df.index)
    out["breakout_level"] = breakout_level
    out["exit_level"] = exit_level
    out["vol_median_act"] = vol_median_act
    out["vol_median_ref"] = vol_median_ref
    out["umbral_serie"] = umbral_serie
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n_tend, n_act, n_ref, umbral_estres, n_salida):
    ind = indicators(df, n_tend, n_act, n_ref, umbral_estres, n_salida)
    close = df["close"]

    ruptura_alcista = close > ind["breakout_level"]
    actividad_normal = ind["vol_median_act"] < ind["umbral_serie"]

    ruptura_bajista = close < ind["exit_level"]
    actividad_estres = ind["vol_median_act"] > ind["umbral_serie"]

    entries = (ruptura_alcista & actividad_normal).fillna(False).astype(bool)
    exits = (ruptura_bajista | actividad_estres).fillna(False).astype(bool)

    return entries, exits