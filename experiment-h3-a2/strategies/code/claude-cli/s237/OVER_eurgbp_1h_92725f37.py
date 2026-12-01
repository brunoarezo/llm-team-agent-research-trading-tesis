import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 23, "int"),
    "n_rango": (2, 10, "int"),
    "n_ref": (50, 300, "int"),
    "hold_bars": (3, 15, "int"),
    "umbral_relativo": (0.5, 1.5, "float"),
}


def indicators(df, hora_entrada, n_rango, n_ref, hold_bars, umbral_relativo):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango verdadero (true range) clásico, sin usar información futura.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media móvil (causal) del rango verdadero sobre las últimas n_rango barras.
    tr_roll = tr.rolling(window=n_rango, min_periods=n_rango).mean()

    # Mediana móvil (causal) de referencia sobre las últimas n_ref barras.
    ref_median = tr.rolling(window=n_ref, min_periods=n_ref).median()

    umbral = ref_median * umbral_relativo

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["tr_roll"] = tr_roll
    out["ref_median"] = ref_median
    out["umbral"] = umbral
    return out


def generate_signals(df, hora_entrada, n_rango, n_ref, hold_bars, umbral_relativo):
    ind = indicators(df, hora_entrada, n_rango, n_ref, hold_bars, umbral_relativo)

    # Solo se evalúa la entrada en la barra que cierra a la hora de entrada
    # (cierre de la sesión europea), ya cerrada.
    hora_mask = df.index.hour == hora_entrada

    # Sesión reciente tranquila: el rango verdadero medio de las últimas
    # n_rango barras está por debajo de la mediana de referencia (escalada
    # por umbral_relativo), lo que descarta noches con evento en curso.
    condicion_calma = ind["tr_roll"] < ind["umbral"]

    entries = (hora_mask & condicion_calma).fillna(False).astype(bool)

    # Salida incondicional por tiempo: hold_bars barras después de la
    # entrada (coincide con la reapertura de Londres). Un shift positivo
    # solo usa información pasada, es causal.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits