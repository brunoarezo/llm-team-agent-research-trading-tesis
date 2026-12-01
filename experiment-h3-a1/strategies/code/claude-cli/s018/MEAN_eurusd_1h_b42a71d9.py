import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio_asia": (0, 4, "int"),
    "hora_fin_asia": (5, 9, "int"),
    "k_desp": (1.0, 3.0, "float"),
    "n_dias": (10, 40, "int"),
    "hold_bars": (4, 16, "int"),
}


def _dia_y_horas(df):
    idx = df.index
    horas = idx.hour
    dia = idx.normalize()
    return horas, dia


def _niveles_por_dia(df, hora_inicio_asia, hora_fin_asia, n_dias):
    """
    Calcula, para cada día calendario, el cierre de la primera y la última
    barra de la ventana asiática (hora_inicio_asia..hora_fin_asia, ambas
    inclusive), el retorno de esa ventana y la desviación típica de ese
    retorno sobre las n_dias sesiones anteriores (excluyendo el día en
    curso, vía shift(1), para no usar información del propio día en el
    umbral).
    """
    horas, dia = _dia_y_horas(df)
    asia_mask = (horas >= hora_inicio_asia) & (horas <= hora_fin_asia)

    tmp = pd.DataFrame({"close": df["close"], "dia": dia})[asia_mask]
    grp = tmp.groupby("dia")["close"]

    primer_cierre_asia = grp.first()
    ultimo_cierre_asia = grp.last()
    ret_asia_dia = ultimo_cierre_asia / primer_cierre_asia - 1.0

    # Volatilidad histórica del desplazamiento asiático: solo sesiones
    # previas ya completadas (shift(1) evita usar la sesión del día actual).
    std_ret_asia_dia = (
        ret_asia_dia.rolling(window=n_dias, min_periods=n_dias).std().shift(1)
    )

    return primer_cierre_asia, ret_asia_dia, std_ret_asia_dia


def indicators(df, hora_inicio_asia, hora_fin_asia, k_desp, n_dias, hold_bars):
    horas, dia = _dia_y_horas(df)
    primer_cierre_asia, ret_asia_dia, std_ret_asia_dia = _niveles_por_dia(
        df, hora_inicio_asia, hora_fin_asia, n_dias
    )

    # La información de la sesión asiática de un día solo se conoce, barra
    # a barra, a partir de que esa sesión ha cerrado por completo.
    post_asia_mask = horas > hora_fin_asia

    dia_series = pd.Series(dia, index=df.index)
    ret_asia_full = dia_series.map(ret_asia_dia)
    std_full = dia_series.map(std_ret_asia_dia)
    nivel_full = dia_series.map(primer_cierre_asia)

    ret_asia_vis = ret_asia_full.where(post_asia_mask)
    std_vis = std_full.where(post_asia_mask)
    nivel_vis = nivel_full.where(post_asia_mask)
    umbral_vis = -k_desp * std_vis

    out = pd.DataFrame(index=df.index)
    out["ret_asia"] = ret_asia_vis
    out["ret_asia_std"] = std_vis
    out["umbral_entrada"] = umbral_vis
    out["nivel_recuperacion"] = nivel_vis
    return out


def generate_signals(df, hora_inicio_asia, hora_fin_asia, k_desp, n_dias, hold_bars):
    ind = indicators(df, hora_inicio_asia, hora_fin_asia, k_desp, n_dias, hold_bars)
    horas, dia = _dia_y_horas(df)
    idx = df.index
    close = df["close"]
    n = len(idx)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    post_asia_mask = horas > hora_fin_asia
    if not post_asia_mask.any():
        return entries, exits

    condicion = (
        (ind["ret_asia"] < ind["umbral_entrada"])
        & ind["ret_asia"].notna()
        & ind["umbral_entrada"].notna()
        & post_asia_mask
    )

    # Primera barra posterior al cierre de la sesión asiática de cada día.
    post_idx = idx[post_asia_mask]
    post_dias = dia[post_asia_mask]
    primera_barra_post_asia = pd.Series(post_idx, index=post_dias).groupby(
        level=0
    ).first()

    for _, entry_ts in primera_barra_post_asia.items():
        if not bool(condicion.loc[entry_ts]):
            continue

        nivel = ind["nivel_recuperacion"].loc[entry_ts]
        if pd.isna(nivel):
            continue

        pos = idx.get_loc(entry_ts)
        entries.iloc[pos] = True

        fin_pos = min(pos + hold_bars, n - 1)
        exit_pos = None
        for p in range(pos + 1, fin_pos + 1):
            if close.iloc[p] >= nivel:
                exit_pos = p
                break
        if exit_pos is None:
            exit_pos = fin_pos

        exits.iloc[exit_pos] = True

    return entries, exits