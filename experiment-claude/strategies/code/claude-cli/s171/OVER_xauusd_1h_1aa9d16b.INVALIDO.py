import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (20, 22, "int"),
    "hora_salida": (2, 6, "int"),
    "rango_pct": (0.10, 0.60, "float"),
    "ventana_sesiones": (30, 90, "int"),
    "hold_max": (6, 20, "int"),
}


def _rango_relativo_diario(df):
    # Rango verdadero relativo (max-min)/close_ultimo de cada sesion (dia
    # calendario) construido solo con las barras de ESE dia.
    dia = df.index.normalize()
    tmp = df.assign(_dia=dia)
    agg = tmp.groupby('_dia').agg(
        high_max=('high', 'max'),
        low_min=('low', 'min'),
        close_last=('close', 'last'),
    )
    rango = (agg['high_max'] - agg['low_min']) / agg['close_last']
    return rango  # Serie indexada por dia calendario (orden temporal)


def _percentil_historico(rango_diario, ventana_sesiones):
    # Percentil (0-1) del valor de cada dia dentro de la ventana de sus
    # `ventana_sesiones` sesiones mas recientes (incluida ella misma).
    def _rank_ultimo(x):
        return (x <= x[-1]).mean()

    min_periodos = max(5, ventana_sesiones // 3)
    return rango_diario.rolling(ventana_sesiones, min_periods=min_periodos).apply(
        _rank_ultimo, raw=True
    )


def indicators(df, hora_entrada, hora_salida, rango_pct, ventana_sesiones, hold_max):
    rango_diario = _rango_relativo_diario(df)
    percentil_diario = _percentil_historico(rango_diario, ventana_sesiones)

    # Se usa shift(1) sobre la serie DIARIA: en la barra del dia D solo se
    # conoce la sesion D-1, ya cerrada por completo antes de que empiece D.
    rango_sesion_previa = rango_diario.shift(1)
    percentil_sesion_previa = percentil_diario.shift(1)

    dia = df.index.normalize()
    dia_serie = pd.Series(dia, index=df.index)

    out = pd.DataFrame(index=df.index)
    out['rango_rel_sesion_previa'] = dia_serie.map(rango_sesion_previa).values
    out['percentil_rango_sesion_previa'] = dia_serie.map(percentil_sesion_previa).values
    out['hora'] = df.index.hour.values
    return out


def generate_signals(df, hora_entrada, hora_salida, rango_pct, ventana_sesiones, hold_max):
    ind = indicators(df, hora_entrada, hora_salida, rango_pct, ventana_sesiones, hold_max)

    horas = df.index.hour
    es_hora_entrada = (horas == hora_entrada)
    es_hora_salida = (horas == hora_salida)

    condicion_rango = ind['percentil_rango_sesion_previa'] < rango_pct
    entradas = (es_hora_entrada & condicion_rango.fillna(False).to_numpy())
    entradas = pd.Series(entradas, index=df.index).astype(bool)

    n = len(df)
    es_hora_salida_arr = es_hora_salida.to_numpy()
    salidas = np.zeros(n, dtype=bool)

    idx_entradas = np.flatnonzero(entradas.to_numpy())

    for i in idx_entradas:
        # Salida en la primera hora_salida que aparezca, salvo que
        # transcurran antes hold_max barras desde la entrada: en ese caso
        # se fuerza el cierre en esa barra limite.
        limite_hold = min(i + hold_max, n - 1)
        j = i + 1
        salida_idx = limite_hold
        while j <= limite_hold:
            if es_hora_salida_arr[j]:
                salida_idx = j
                break
            j += 1
        salidas[salida_idx] = True

    salidas = pd.Series(salidas, index=df.index)

    return entradas, salidas