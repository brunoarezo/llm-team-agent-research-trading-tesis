import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "umbral_caida": (0.5, 5.0, "float"),
    "dia_salida": (3, 5, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, ma_n, umbral_caida, dia_salida, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    ret_barra = close.pct_change() * 100.0

    weekday = pd.Series(df.index.weekday, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr14"] = atr
    out["ret_barra_pct"] = ret_barra
    out["weekday"] = weekday
    out["dist_close_ma"] = close - ma
    return out


def generate_signals(df, ma_n, umbral_caida, dia_salida, stop_atr):
    close = df["close"]
    ind = indicators(df, ma_n, umbral_caida, dia_salida, stop_atr)

    weekday = ind["weekday"]
    ma = ind["ma"]
    ret_barra = ind["ret_barra_pct"]
    atr = ind["atr14"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dia_salida = int(round(dia_salida))
    dia_salida = min(max(dia_salida, 2), 4)  # miercoles(2) a viernes(4)

    idx = df.index

    in_position = False
    entry_price = None
    entry_week = None

    for i in range(1, n):
        wd = weekday.iloc[i]
        wd_prev = weekday.iloc[i - 1]

        if not in_position:
            # condicion de entrada: primera barra del martes (o primer dia
            # habil siguiente si el martes no cotiza), usando el cierre y
            # retorno de la ULTIMA barra del dia habil anterior (lunes u
            # otro dia previo disponible)
            es_dia_objetivo = wd == 1  # martes
            es_primer_barra_del_dia = wd != wd_prev
            # si el martes no existe en el indice, el "primer dia habil
            # siguiente" sera el proximo dia distinto de lunes que aparezca
            # justo despues de un lunes (o de otro dia no-martes previo)
            dia_anterior_es_lunes_o_gap = wd_prev == 0 or (wd_prev != wd and wd_prev < wd - 1 if wd_prev < wd else True)

            condicion_dia = (es_dia_objetivo and es_primer_barra_del_dia)
            # fallback: si nunca aparece martes tras un lunes en la serie
            # (gap), se admite el primer dia habil distinto de lunes que
            # sigue inmediatamente a un lunes
            condicion_fallback = (wd_prev == 0 and wd != 0 and es_primer_barra_del_dia and wd != 1)

            if condicion_dia or condicion_fallback:
                if not np.isnan(ma.iloc[i - 1]) and not np.isnan(ret_barra.iloc[i - 1]):
                    tendencia_ok = close.iloc[i - 1] > ma.iloc[i - 1]
                    no_cascada = ret_barra.iloc[i - 1] >= -umbral_caida
                    if tendencia_ok and no_cascada:
                        entries.iloc[i] = True
                        in_position = True
                        entry_price = close.iloc[i]
        else:
            salir = False

            if wd == dia_salida and wd != weekday.iloc[i - 1]:
                salir = True

            if not salir and not np.isnan(atr.iloc[i]) and entry_price is not None:
                if close.iloc[i] <= entry_price - stop_atr * atr.iloc[i]:
                    salir = True

            if salir:
                exits.iloc[i] = True
                in_position = False
                entry_price = None

    return entries, exits