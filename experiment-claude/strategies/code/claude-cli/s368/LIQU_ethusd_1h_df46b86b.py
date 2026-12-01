import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (0.5, 5.0, "float"),
    "hora_reapertura": (0, 12, "int"),
    "hold_max": (12, 72, "int"),
}


def _viernes_close_por_barra(df):
    """Para cada barra, devuelve el cierre de la última barra del viernes
    anterior o igual (sin usar información futura)."""
    es_viernes = df.index.dayofweek == 4
    viernes_close = pd.Series(np.where(es_viernes, df["close"], np.nan), index=df.index)
    viernes_close = viernes_close.ffill()
    return viernes_close


def indicators(df, umbral_caida, hora_reapertura, hold_max):
    dow = df.index.dayofweek  # 5 = sábado, 6 = domingo, 0 = lunes
    es_fin_de_semana = (dow == 5) | (dow == 6)
    es_lunes = dow == 0

    viernes_close = _viernes_close_por_barra(df)

    caida_pct = (df["close"] - viernes_close) / viernes_close * 100.0
    retorno_barra = df["close"].pct_change() * 100.0

    hora = df.index.hour
    reapertura_lunes = es_lunes & (hora >= hora_reapertura)

    out = pd.DataFrame(index=df.index)
    out["viernes_close"] = viernes_close
    out["caida_pct"] = caida_pct
    out["retorno_barra"] = retorno_barra
    out["es_fin_de_semana"] = es_fin_de_semana.astype(float)
    out["reapertura_lunes"] = reapertura_lunes.astype(float)
    return out


def generate_signals(df, umbral_caida, hora_reapertura, hold_max):
    ind = indicators(df, umbral_caida, hora_reapertura, hold_max)

    es_fin_de_semana = ind["es_fin_de_semana"] == 1.0
    reapertura_lunes = ind["reapertura_lunes"] == 1.0

    condicion_entrada = (
        es_fin_de_semana
        & (ind["caida_pct"] < -umbral_caida)
        & (ind["retorno_barra"] < 0)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    viernes_close_entrada = np.nan

    cond_arr = condicion_entrada.to_numpy()
    reap_arr = reapertura_lunes.to_numpy()
    close_arr = df["close"].to_numpy()
    vfriday_arr = ind["viernes_close"].to_numpy()

    for i in range(n):
        if not en_posicion:
            if cond_arr[i]:
                # La señal de entrada se marca en la barra actual; el motor
                # de backtest ejecuta en la apertura de la barra siguiente.
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
                viernes_close_entrada = vfriday_arr[i]
        else:
            barras_en_posicion += 1
            salir = False

            if reap_arr[i]:
                salir = True
            elif not np.isnan(viernes_close_entrada) and close_arr[i] >= viernes_close_entrada:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                viernes_close_entrada = np.nan

    return entries, exits