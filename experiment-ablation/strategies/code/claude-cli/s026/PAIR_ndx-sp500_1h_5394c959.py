import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sesiones": (10, 90, "int"),
    "umbral_k": (1.0, 3.0, "float"),
}

# Anclas horarias fijas del contrato (UTC), no son parámetros libres:
# el cierre de contado EE.UU. y la ventana nocturna definen la estrategia, no se optimizan.
_ANCLA_SESION_HORA = 21   # cierre de contado EE.UU.: aquí arranca la sesión nocturna (spread = 0)
_FIN_VENTANA_HORA = 13    # a partir de esta hora deja de evaluarse (excluida)
_HORA_APERTURA = 13       # la barra horaria [13:00, 14:00) contiene la apertura de contado (13:30 UTC)


def _sesion_id(idx):
    """Id de sesión nocturna: fecha del ancla de 21:00 UTC más reciente (<= barra actual)."""
    horas = idx.hour
    base = idx.normalize()
    anterior = base - pd.Timedelta(days=1)
    ancla = np.where(horas >= _ANCLA_SESION_HORA, base.values, anterior.values)
    return pd.Series(ancla, index=idx)


def indicators(df_a, df_b, n_sesiones, umbral_k):
    idx = df_a.index
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(idx)

    sesion = _sesion_id(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # retorno log acumulado desde el ancla de la sesión (solo usa precios <= barra actual)
    ancla_a = log_a.groupby(sesion).transform("first")
    ancla_b = log_b.groupby(sesion).transform("first")
    cum_a = log_a - ancla_a
    cum_b = log_b - ancla_b
    spread = cum_a - cum_b

    ventana_nocturna = pd.Series(
        (idx.hour >= _ANCLA_SESION_HORA) | (idx.hour < _FIN_VENTANA_HORA), index=idx
    )
    salida_obligatoria = pd.Series(idx.hour == _HORA_APERTURA, index=idx)

    # desplazamiento nocturno total de cada sesión: último valor del spread dentro de la ventana
    spread_nocturno = spread.where(ventana_nocturna)
    valor_por_sesion = spread_nocturno.groupby(sesion).last()

    # desviación típica de las últimas n_sesiones COMPLETAS y PREVIAS (shift evita usar la sesión en curso)
    std_por_sesion = valor_por_sesion.rolling(n_sesiones, min_periods=n_sesiones).std()
    std_por_sesion_previa = std_por_sesion.shift(1)

    umbral_std = sesion.map(std_por_sesion_previa)
    umbral_std.index = idx

    banda_superior = umbral_k * umbral_std
    banda_inferior = -umbral_k * umbral_std
    z = spread / umbral_std.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "umbral_std": umbral_std,
            "banda_superior": banda_superior,
            "banda_inferior": banda_inferior,
            "z": z,
            "ventana_nocturna": ventana_nocturna,
            "salida_obligatoria": salida_obligatoria,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_sesiones, umbral_k):
    ind = indicators(df_a, df_b, n_sesiones, umbral_k)
    idx = ind.index

    spread = ind["spread"]
    banda_superior = ind["banda_superior"]
    banda_inferior = ind["banda_inferior"]
    ventana_nocturna = ind["ventana_nocturna"].astype(bool)
    salida_obligatoria = ind["salida_obligatoria"].astype(bool)

    valido = spread.notna() & banda_superior.notna() & banda_inferior.notna()

    # condición cruda: spread barato -> largo ndx/corto sp500 ; spread caro -> corto ndx/largo sp500
    crudo_largo = ventana_nocturna & valido & (spread < banda_inferior)
    crudo_corto = ventana_nocturna & valido & (spread > banda_superior)

    # solo el primer cruce de umbral dispara la señal (evita reentradas repetidas mientras persiste)
    primer_cruce_largo = crudo_largo & ~crudo_largo.shift(1, fill_value=False)
    primer_cruce_corto = crudo_corto & ~crudo_corto.shift(1, fill_value=False)

    spread_prev = spread.shift(1)
    cruce_al_alza = (spread >= 0) & (spread_prev < 0)
    cruce_a_la_baja = (spread <= 0) & (spread_prev > 0)

    rl0 = primer_cruce_largo.to_numpy()
    rs0 = primer_cruce_corto.to_numpy()
    cross_up = cruce_al_alza.fillna(False).to_numpy()
    cross_dn = cruce_a_la_baja.fillna(False).to_numpy()
    mand = salida_obligatoria.to_numpy()

    n = len(idx)
    out_entrada_largo = np.zeros(n, dtype=bool)
    out_entrada_corto = np.zeros(n, dtype=bool)
    out_salida_largo = np.zeros(n, dtype=bool)
    out_salida_corto = np.zeros(n, dtype=bool)

    # máquina de estados hacia adelante (solo mira i y valores anteriores): garantiza que en
    # cada barra como mucho una de las cuatro señales sea verdadera y que solo se cierre la
    # pata que realmente está abierta, con el stop de tiempo obligatorio en la apertura de EE.UU.
    estado = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    for i in range(n):
        if estado == 0:
            if rl0[i]:
                out_entrada_largo[i] = True
                estado = 1
            elif rs0[i]:
                out_entrada_corto[i] = True
                estado = -1
        elif estado == 1:
            if cross_up[i] or mand[i]:
                out_salida_largo[i] = True
                estado = 0
        elif estado == -1:
            if cross_dn[i] or mand[i]:
                out_salida_corto[i] = True
                estado = 0

    entradas_largo = pd.Series(out_entrada_largo, index=idx)
    salidas_largo = pd.Series(out_salida_largo, index=idx)
    entradas_corto = pd.Series(out_entrada_corto, index=idx)
    salidas_corto = pd.Series(out_salida_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto