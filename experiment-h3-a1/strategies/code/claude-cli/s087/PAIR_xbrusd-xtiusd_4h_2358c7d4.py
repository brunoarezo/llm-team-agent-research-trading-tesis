import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 80, "int"),
    "k_entrada": (1.0, 4.0, "float"),
    "k_salida": (0.1, 0.6, "float"),
    "hold_max": (20, 200, "int"),
}


def _construir_ancla_semanal(s):
    """
    Devuelve una serie alineada con s que contiene, en cada barra,
    el valor de s observado en el ULTIMO cierre de viernes ya
    materializado (semana anterior completa), y una serie con el
    numero de barras transcurridas desde ese ancla.

    No usa informacion futura: el ancla de una semana solo se activa
    a partir de la primera barra de la semana siguiente al viernes
    en que se fijo, y se calcula exclusivamente con datos <= ese
    viernes.
    """
    idx = s.index
    dow = idx.dayofweek  # 0=lunes ... 4=viernes, 5=sabado, 6=domingo
    iso_year = idx.isocalendar().year.to_numpy()
    iso_week = idx.isocalendar().week.to_numpy()

    n = len(s)
    ancla = np.full(n, np.nan)
    barras_desde_ancla = np.full(n, np.nan)

    s_vals = s.to_numpy()

    ultimo_valor_viernes = np.nan  # valor de s en el ultimo cierre de viernes ya visto
    semana_del_ultimo_viernes = (None, None)
    barras_desde_ese_viernes = 0

    # semana actual en curso, para saber cuando cambiamos de semana
    semana_actual = (None, None)

    for i in range(n):
        semana_i = (iso_year[i], iso_week[i])

        if semana_i != semana_actual:
            # cambio de semana: si ya teniamos un viernes materializado
            # de una semana anterior, ese es el ancla vigente para toda
            # esta nueva semana.
            semana_actual = semana_i
            barras_desde_ese_viernes = 0
        else:
            barras_desde_ese_viernes += 1

        # el ancla vigente en la barra i es el ultimo viernes cerrado
        # de una semana ESTRICTAMENTE anterior a semana_i
        if semana_del_ultimo_viernes != (None, None) and semana_del_ultimo_viernes != semana_i:
            ancla[i] = ultimo_valor_viernes
            barras_desde_ancla[i] = barras_desde_ese_viernes
        else:
            ancla[i] = np.nan
            barras_desde_ancla[i] = np.nan

        # tras usar (o no) el ancla en esta barra, comprobamos si ESTA
        # barra es un cierre de viernes para materializar/actualizar
        # el ancla que se usara desde la semana siguiente en adelante.
        if dow[i] == 4:  # viernes
            ultimo_valor_viernes = s_vals[i]
            semana_del_ultimo_viernes = semana_i

    return (
        pd.Series(ancla, index=idx),
        pd.Series(barras_desde_ancla, index=idx),
    )


def _preparar(df_a, df_b, vol_n):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    s = np.log(close_a) - np.log(close_b)

    ancla, barras_desde_ancla = _construir_ancla_semanal(s)

    d = s - ancla

    ds = s.diff()
    vol_base = ds.rolling(window=vol_n, min_periods=vol_n).std()

    escala = vol_base * np.sqrt(barras_desde_ancla.clip(lower=1))

    return s, ancla, d, escala, barras_desde_ancla


def indicators(df_a, df_b, vol_n, k_entrada, k_salida, hold_max):
    s, ancla, d, escala, barras_desde_ancla = _preparar(df_a, df_b, vol_n)

    umbral_entrada = k_entrada * escala
    umbral_salida = k_salida * escala

    out = pd.DataFrame(
        {
            "spread_log": s,
            "ancla_semanal": ancla,
            "desvio_ancla": d,
            "escala": escala,
            "barras_desde_ancla": barras_desde_ancla,
            "umbral_entrada": umbral_entrada,
            "umbral_salida": umbral_salida,
        },
        index=s.index,
    )
    return out


def generate_signals(df_a, df_b, vol_n, k_entrada, k_salida, hold_max):
    s, ancla, d, escala, barras_desde_ancla = _preparar(df_a, df_b, vol_n)

    idx = s.index
    n = len(idx)

    umbral_entrada = k_entrada * escala
    umbral_salida = k_salida * escala

    valido = escala.notna() & d.notna() & (escala > 0)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    d_vals = d.to_numpy()
    ue_vals = umbral_entrada.to_numpy()
    us_vals = umbral_salida.to_numpy()
    valido_vals = valido.to_numpy()

    iso_year = idx.isocalendar().year.to_numpy()
    iso_week = idx.isocalendar().week.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0
    semana_de_entrada = (None, None)

    for i in range(n):
        semana_i = (iso_year[i], iso_week[i])

        if posicion != 0:
            barras_en_posicion += 1

            cambio_semana_ancla = semana_de_entrada != semana_i
            venc_hold = barras_en_posicion >= hold_max

            salir = cambio_semana_ancla or venc_hold

            if not salir and valido_vals[i]:
                if abs(d_vals[i]) < us_vals[i]:
                    salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
                semana_de_entrada = (None, None)

        if posicion == 0 and valido_vals[i]:
            if d_vals[i] < -ue_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
                semana_de_entrada = semana_i
            elif d_vals[i] > ue_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
                semana_de_entrada = semana_i

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto