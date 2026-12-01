import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (18, 22, "int"),
    "hold_bars": (4, 16, "int"),
    "rango_mult": (1.5, 4.0, "float"),
    "rango_periodo": (10, 40, "int"),
}


def indicators(df, hora_cierre, hold_bars, rango_mult, rango_periodo):
    rango = df["high"] - df["low"]
    rango_medio = rango.rolling(rango_periodo, min_periods=rango_periodo).mean()
    rango_ratio = rango / rango_medio

    hora = pd.Series(df.index.hour, index=df.index)
    es_hora_cierre = (hora == hora_cierre).astype(int)

    dia = pd.Series(df.index.date, index=df.index)
    primera_barra_dia = (dia != dia.shift(1)).astype(int)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["rango_ratio"] = rango_ratio
    out["hora"] = hora
    out["es_hora_cierre"] = es_hora_cierre
    out["primera_barra_dia"] = primera_barra_dia
    return out


def generate_signals(df, hora_cierre, hold_bars, rango_mult, rango_periodo):
    ind = indicators(df, hora_cierre, hold_bars, rango_mult, rango_periodo)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    es_hora_cierre = ind["es_hora_cierre"].values.astype(bool)
    rango_ratio = ind["rango_ratio"].values
    primera_barra_dia = ind["primera_barra_dia"].values.astype(bool)

    filtro_rango_ok = np.where(
        np.isnan(rango_ratio), False, rango_ratio <= rango_mult
    )

    entry_idx = []
    for i in range(n):
        if es_hora_cierre[i] and filtro_rango_ok[i]:
            entries.iloc[i] = True
            entry_idx.append(i)

    for i in entry_idx:
        exit_i = i + hold_bars
        # Corte duro: si excede hold_bars, salir en la primera barra
        # de la siguiente sesion americana (primera_barra_dia) si aparece antes.
        limite = min(exit_i, n - 1)
        # buscar primera barra de sesion siguiente dentro de la ventana [i+1, limite]
        corte_aplicado = False
        for j in range(i + 1, min(exit_i, n - 1) + 1):
            if primera_barra_dia[j]:
                exits.iloc[j] = True
                corte_aplicado = True
                break
        if not corte_aplicado:
            if exit_i < n:
                exits.iloc[exit_i] = True
            else:
                exits.iloc[n - 1] = True

    return entries, exits