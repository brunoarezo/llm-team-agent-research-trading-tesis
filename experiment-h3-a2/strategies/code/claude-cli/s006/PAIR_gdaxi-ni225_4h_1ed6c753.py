import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_mom": (60, 200, "int"),
    "ventana_media": (150, 350, "int"),
    "ventana_vol": (60, 200, "int"),
    "stop_desv": (1.0, 3.5, "float"),
}


def _spread_momentum(df_a, df_b, ventana_mom):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    rel = log_a - log_b
    momentum = rel - rel.shift(ventana_mom)
    return rel, momentum


def indicators(df_a, df_b, ventana_mom, ventana_media, ventana_vol, stop_desv):
    rel, momentum = _spread_momentum(df_a, df_b, ventana_mom)

    media_momentum = momentum.rolling(ventana_media, min_periods=ventana_media).mean()
    vol_spread = rel.diff().rolling(ventana_vol, min_periods=ventana_vol).std()

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = rel
    out["momentum"] = momentum
    out["media_momentum"] = media_momentum
    out["vol_spread"] = vol_spread
    out["umbral_stop"] = stop_desv * vol_spread
    return out


def generate_signals(df_a, df_b, ventana_mom, ventana_media, ventana_vol, stop_desv):
    ind = indicators(df_a, df_b, ventana_mom, ventana_media, ventana_vol, stop_desv)

    momentum = ind["momentum"]
    media_momentum = ind["media_momentum"]
    vol_spread = ind["vol_spread"]
    rel = ind["log_ratio"]

    valido = momentum.notna() & media_momentum.notna() & vol_spread.notna()

    # Señal cruda de régimen: spread "barato" (largo) vs "caro" (corto),
    # exigiendo que el momentum supere su propia media móvil en valor absoluto.
    regimen_largo = valido & (momentum > 0) & (momentum > media_momentum)
    regimen_corto = valido & (momentum < 0) & (momentum < media_momentum)

    # Desplazamos una barra para operar sobre la barra siguiente al cierre
    # de la señal (evita usar el propio cierre que la genera antes de tiempo).
    regimen_largo = regimen_largo.shift(1).fillna(False)
    regimen_corto = regimen_corto.shift(1).fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    rel_vals = rel.values
    umbral_stop_vals = ind["umbral_stop"].values
    reg_largo_vals = regimen_largo.values
    reg_corto_vals = regimen_corto.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    rel_entrada = np.nan

    for i in range(n):
        rl = reg_largo_vals[i]
        rc = reg_corto_vals[i]
        r = rel_vals[i]
        stop = umbral_stop_vals[i]

        if posicion == 1:
            perdida = rel_entrada - r  # spread se ha estrechado en contra
            stop_hit = (not np.isnan(stop)) and (perdida > stop)
            if rc or stop_hit:
                salidas_largo.iloc[i] = True
                posicion = 0
                rel_entrada = np.nan
        elif posicion == -1:
            perdida = r - rel_entrada  # spread se ha ampliado en contra
            stop_hit = (not np.isnan(stop)) and (perdida > stop)
            if rl or stop_hit:
                salidas_corto.iloc[i] = True
                posicion = 0
                rel_entrada = np.nan

        if posicion == 0:
            if rl:
                entradas_largo.iloc[i] = True
                posicion = 1
                rel_entrada = r
            elif rc:
                entradas_corto.iloc[i] = True
                posicion = -1
                rel_entrada = r

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto