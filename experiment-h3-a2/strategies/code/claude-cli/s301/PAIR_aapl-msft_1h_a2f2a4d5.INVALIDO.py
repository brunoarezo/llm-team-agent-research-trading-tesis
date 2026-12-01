import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 80, "int"),
    "z_entrada": (0.5, 3.0, "float"),
    "frac_objetivo": (0.2, 0.9, "float"),
}


def _sesion_id(index):
    return pd.Series(index.date, index=index)


def _apertura_returns(df):
    ses = _sesion_id(df.index)
    close = df["close"]
    dias = ses.drop_duplicates()
    primera_close = close.groupby(ses).first()
    ultima_close_prev = close.groupby(ses).last().shift(1)
    r_open = (primera_close / ultima_close_prev - 1.0)
    return r_open, ses


def _serie_por_barra(valores_por_dia, ses):
    return ses.map(valores_por_dia)


def indicators(df_a, df_b, n_vol, umbral_z, frac_objetivo):
    r_open_a, ses_a = _apertura_returns(df_a)
    r_open_b, ses_b = _apertura_returns(df_b)

    d = (r_open_a - r_open_b)
    sd_d = d.rolling(window=n_vol, min_periods=n_vol).std()
    sd_d_shift = sd_d.shift(1)
    d_shift = d.shift(1)

    ses = ses_a
    d_barra = _serie_por_barra(d_shift, ses)
    sd_barra = _serie_por_barra(sd_d_shift, ses)

    z = d_barra / sd_barra.replace(0.0, np.nan)

    es_primera_barra = ses != ses.shift(1)
    ultima_del_dia = ses != ses.shift(-1)

    df_ind = pd.DataFrame(index=df_a.index)
    df_ind["dislocacion_apertura"] = d_barra
    df_ind["sd_dislocacion"] = sd_barra
    df_ind["z_dislocacion"] = z
    df_ind["es_primera_barra_sesion"] = es_primera_barra
    df_ind["es_ultima_barra_sesion"] = ultima_del_dia
    df_ind["umbral_z"] = umbral_z
    df_ind["frac_objetivo"] = frac_objetivo

    return df_ind


def generate_signals(df_a, df_b, n_vol, umbral_z, frac_objetivo):
    ind = indicators(df_a, df_b, n_vol, umbral_z, frac_objetivo)

    idx = df_a.index
    es_primera = ind["es_primera_barra_sesion"].fillna(False)
    es_ultima = ind["es_ultima_barra_sesion"].fillna(False)
    z = ind["z_dislocacion"]

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    ses = _sesion_id(idx)
    dias = ses.unique()

    pos = 0  # 0 sin posicion, 1 largo, -1 corto
    d_entrada_dia = None
    dislocacion_dia = ind["dislocacion_apertura"]
    frac = frac_objetivo

    for dia in dias:
        mask_dia = (ses.values == dia)
        barras_dia = np.where(mask_dia)[0]
        if len(barras_dia) == 0:
            continue

        for pos_barra in barras_dia:
            es_primera_b = es_primera.iloc[pos_barra]
            es_ultima_b = es_ultima.iloc[pos_barra]
            z_b = z.iloc[pos_barra]
            d_b = dislocacion_dia.iloc[pos_barra]

            if pos == 0:
                if es_primera_b and pd.notna(z_b):
                    if z_b < -umbral_z:
                        entradas_largo.iloc[pos_barra] = True
                        pos = 1
                        d_entrada_dia = d_b
                    elif z_b > umbral_z:
                        entradas_corto.iloc[pos_barra] = True
                        pos = -1
                        d_entrada_dia = d_b
            else:
                cerrar = False
                if es_ultima_b:
                    cerrar = True
                elif d_entrada_dia is not None and pd.notna(d_b):
                    if pos == 1 and d_entrada_dia < 0:
                        recuperado = (d_b - d_entrada_dia)
                        objetivo = -d_entrada_dia * frac
                        if recuperado >= objetivo:
                            cerrar = True
                    elif pos == -1 and d_entrada_dia > 0:
                        recuperado = (d_entrada_dia - d_b)
                        objetivo = d_entrada_dia * frac
                        if recuperado >= objetivo:
                            cerrar = True

                if cerrar:
                    if pos == 1:
                        salidas_largo.iloc[pos_barra] = True
                    else:
                        salidas_corto.iloc[pos_barra] = True
                    pos = 0
                    d_entrada_dia = None

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto