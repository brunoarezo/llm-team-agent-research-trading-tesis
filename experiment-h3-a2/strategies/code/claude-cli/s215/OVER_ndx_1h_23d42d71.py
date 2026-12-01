import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mult_rango": (0.4, 1.6, "float"),
    "n_atr": (5, 30, "int"),
    "decil_umbral": (0.10, 0.45, "float"),
    "hold_bars": (3, 20, "int"),
    "hora_cierre": (15, 20, "int"),
}


def _sesion_info(df, hora_cierre):
    """Calcula, para cada barra, si es la última barra completa de la sesión
    (hora == hora_cierre), y el high/low acumulados de la sesión hasta esa
    barra (inclusive), usando solo información ya conocida en esa barra."""
    fecha_sesion = df.index.normalize()
    hora = df.index.hour

    high_dia = df.groupby(fecha_sesion)["high"].cummax()
    low_dia = df.groupby(fecha_sesion)["low"].cummin()

    es_cierre = hora == hora_cierre

    return high_dia, low_dia, es_cierre, fecha_sesion


def indicators(df, mult_rango, n_atr, decil_umbral, hold_bars, hora_cierre):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_media = tr.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)

    high_dia, low_dia, es_cierre, fecha_sesion = _sesion_info(df, hora_cierre)

    rango_dia = (high_dia - low_dia).replace(0, np.nan)
    posicion_en_rango = (close - low_dia) / rango_dia

    rango_rel_atr = tr / atr_media

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_media_previa"] = atr_media
    out["rango_relativo_atr"] = rango_rel_atr
    out["high_dia_acum"] = high_dia
    out["low_dia_acum"] = low_dia
    out["posicion_cierre_en_rango"] = posicion_en_rango
    out["es_barra_cierre_sesion"] = es_cierre.astype(float)

    return out


def generate_signals(df, mult_rango, n_atr, decil_umbral, hold_bars, hora_cierre):
    ind = indicators(df, mult_rango, n_atr, decil_umbral, hold_bars, hora_cierre)

    condicion_rango_bajo = ind["rango_relativo_atr"] < mult_rango
    condicion_cierre_ordenado = ind["posicion_cierre_en_rango"] > decil_umbral
    es_cierre = ind["es_barra_cierre_sesion"] > 0.5

    condicion_valida = (
        ind["atr_media_previa"].notna()
        & ind["posicion_cierre_en_rango"].notna()
    )

    entries = es_cierre & condicion_rango_bajo & condicion_cierre_ordenado & condicion_valida
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    fecha_sesion = df.index.normalize()
    fechas_unicas = fecha_sesion.unique()
    fecha_a_idx_min = {}
    for i, f in enumerate(fecha_sesion):
        if f not in fecha_a_idx_min:
            fecha_a_idx_min[f] = i

    fechas_ordenadas = sorted(fechas_unicas)
    fecha_siguiente_primer_idx = {}
    for j, f in enumerate(fechas_ordenadas):
        if j + 1 < len(fechas_ordenadas):
            siguiente = fechas_ordenadas[j + 1]
            fecha_siguiente_primer_idx[f] = fecha_a_idx_min[siguiente]
        else:
            fecha_siguiente_primer_idx[f] = None

    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        fecha_actual = fecha_sesion[pos]
        idx_reapertura = fecha_siguiente_primer_idx.get(fecha_actual, None)

        limite_hold = pos + hold_bars
        if idx_reapertura is not None:
            salida_pos = min(idx_reapertura, limite_hold)
        else:
            salida_pos = min(limite_hold, n - 1)

        salida_pos = min(salida_pos, n - 1)
        exits.iloc[salida_pos] = True

    return entries, exits