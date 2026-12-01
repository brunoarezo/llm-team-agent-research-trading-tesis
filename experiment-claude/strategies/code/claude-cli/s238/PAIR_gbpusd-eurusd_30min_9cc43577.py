import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (4, 40, "int"),
    "hora_ini": (6, 10, "int"),
}

VENTANA_HORAS = 8  # ventana fija 08:00-16:00 UTC cuando hora_ini=8; parametrizable via hora_ini


def _zscore_spread(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desv = spread.rolling(window=lookback, min_periods=lookback).std()
    zscore = (spread - media) / desv.replace(0.0, np.nan)
    return spread, media, desv, zscore


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, hora_ini):
    spread, media, desv, zscore = _zscore_spread(df_a, df_b, lookback)

    hora = pd.Series(df_a.index.hour, index=df_a.index)
    hora_fin = (hora_ini + VENTANA_HORAS) % 24
    en_ventana = (hora >= hora_ini) & (hora < hora_fin)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = np.log(df_a["close"])
    out["log_b"] = np.log(df_b["close"])
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["hora_utc"] = hora
    out["en_ventana"] = en_ventana
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max, hora_ini):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, hora_ini)
    zscore = ind["zscore"]
    en_ventana = ind["en_ventana"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = zscore.to_numpy()
    ventana_vals = en_ventana.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_vals[i]
        dentro = bool(ventana_vals[i]) if not pd.isna(ventana_vals[i]) else False
        valido = not np.isnan(z) if isinstance(z, float) else not pd.isna(z)

        if posicion != 0:
            barras_en_pos += 1
            salir_por_reversion = valido and abs(z) <= exit_z
            salir_por_tiempo = barras_en_pos >= hold_max
            salir_por_fin_ventana = not dentro
            if salir_por_reversion or salir_por_tiempo or salir_por_fin_ventana:
                if posicion == 1:
                    sal_l[i] = True
                else:
                    sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0 and dentro and valido:
            if z <= -entry_z:
                ent_l[i] = True
                posicion = 1
                barras_en_pos = 0
            elif z >= entry_z:
                ent_c[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=df_a.index)
    salidas_largo = pd.Series(sal_l, index=df_a.index)
    entradas_corto = pd.Series(ent_c, index=df_a.index)
    salidas_corto = pd.Series(sal_c, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto