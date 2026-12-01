import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_minima": (0.01, 0.05, "float"),
    "mult_actividad": (1.0, 2.5, "float"),
    "barras_tramo_final": (1, 5, "int"),
    "hold_barras": (1, 10, "int"),
    "ventana_media": (10, 60, "int"),
}


def _tramo_final_mask(idx, barras_tramo_final):
    # El calendario de sesión (horas en que cotiza el activo) es conocido de
    # antemano: no depende de precios ni volúmenes futuros, solo de la hora
    # del reloj. Se toman las últimas `barras_tramo_final` horas de cotización
    # distintas que aparecen en el índice como "tramo final" de la sesión.
    horas = pd.Index(sorted(set(idx.hour)))
    horas_tramo_final = set(horas[-barras_tramo_final:].tolist())
    return pd.Series(idx.hour, index=idx).isin(horas_tramo_final)


def indicators(df, caida_minima, mult_actividad, barras_tramo_final, hold_barras, ventana_media):
    idx = df.index
    dia = idx.normalize()

    # Retorno acumulado del día hasta el cierre de la barra actual.
    # open_dia es el open de la primera barra del día: es un valor ya
    # observado (anterior o igual en el tiempo) para cualquier barra del
    # mismo día, por lo que no introduce información futura.
    open_dia = df.groupby(dia)["open"].transform("first")
    ret_acum_dia = df["close"] / open_dia - 1.0

    # Volumen medio histórico de la misma hora del día, usando solo días
    # anteriores (shift(1) dentro de cada grupo de la misma hora, ordenado
    # cronológicamente) -> estrictamente causal.
    hora_key = idx.hour
    tmp = pd.DataFrame({"vol": df["volume"].values, "hora": hora_key}, index=idx)
    vol_medio_hora = tmp.groupby("hora")["vol"].transform(
        lambda s: s.shift(1).rolling(window=ventana_media, min_periods=5).mean()
    )

    ratio_actividad = df["volume"] / vol_medio_hora
    ratio_actividad = ratio_actividad.replace([np.inf, -np.inf], np.nan)

    en_tramo_final = _tramo_final_mask(idx, barras_tramo_final).astype(int)

    out = pd.DataFrame(
        {
            "ret_acum_dia": ret_acum_dia,
            "vol_medio_hora": vol_medio_hora,
            "ratio_actividad": ratio_actividad,
            "en_tramo_final": en_tramo_final,
        },
        index=idx,
    )
    return out


def generate_signals(df, caida_minima, mult_actividad, barras_tramo_final, hold_barras, ventana_media):
    ind = indicators(df, caida_minima, mult_actividad, barras_tramo_final, hold_barras, ventana_media)

    en_tramo_final = ind["en_tramo_final"].astype(bool).fillna(False)
    ret_acum_dia = ind["ret_acum_dia"]
    ratio_actividad = ind["ratio_actividad"].fillna(0.0)

    condicion_entrada = (
        en_tramo_final
        & (ret_acum_dia < -caida_minima)
        & (ratio_actividad > mult_actividad)
    ).fillna(False).to_numpy()

    ret_acum_vals = ret_acum_dia.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if condicion_entrada[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            recuperado = ret_acum_vals[i] >= 0.0
            if recuperado or bars_held >= hold_barras:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits