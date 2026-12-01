import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: reversión del spread NDX-GDAXI en 4h por z-score del
# diferencial de retornos acumulados.
#
# "Largo el spread"  = comprar NDX (df_a) y vender GDAXI (df_b).
# "Corto el spread"  = vender NDX (df_a) y comprar GDAXI (df_b).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_ret": (5, 40, "int"),        # barras sobre las que se mide el retorno acumulado
    "n_z": (20, 200, "int"),        # ventana móvil para media/desviación del spread
    "z_entrada": (1.0, 3.0, "float"),   # umbral de entrada del z-score
    "z_salida": (1.0, 4.0, "float"),    # umbral de stop por divergencia adicional
    "hold_max": (10, 120, "int"),   # barras máximas en posición
}


def _spread_zscore(df_a, df_b, n_ret, n_z):
    """Alinea las dos series por fecha y calcula el z-score del diferencial
    de retornos acumulados. Solo usa información hasta la barra actual."""
    idx = df_a.index.union(df_b.index).sort_values()

    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    # Solo se considera "cotizado" el instrumento en las barras que traía
    # originalmente (no se rellena hacia adelante con datos ajenos).
    ret_a = close_a.pct_change(n_ret)
    ret_b = close_b.pct_change(n_ret)

    ambos_cotizan = df_a["close"].reindex(idx).notna() & df_b["close"].reindex(idx).notna()

    spread = (ret_a - ret_b).where(ambos_cotizan)

    media = spread.rolling(n_z).mean()
    desv = spread.rolling(n_z).std().replace(0.0, np.nan)
    z = (spread - media) / desv
    z = z.where(ambos_cotizan)

    return idx, ret_a, ret_b, spread, media, desv, z


def indicators(df_a, df_b, n_ret, n_z, z_entrada, z_salida, hold_max):
    idx, ret_a, ret_b, spread, media, desv, z = _spread_zscore(df_a, df_b, n_ret, n_z)

    out = pd.DataFrame(
        {
            "ret_acum_a": ret_a,
            "ret_acum_b": ret_b,
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "zscore": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_ret, n_z, z_entrada, z_salida, hold_max):
    idx, ret_a, ret_b, spread, media, desv, z = _spread_zscore(df_a, df_b, n_ret, n_z)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    pos = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if pos == 0:
            if zi < -z_entrada:
                entradas_largo.iat[i] = True
                pos = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto.iat[i] = True
                pos = -1
                barras_en_pos = 0

        elif pos == 1:
            barras_en_pos += 1
            # objetivo: el z-score vuelve a cruzar cero (reversión lograda)
            # stop: el spread se sigue alejando más allá de z_salida
            # tiempo: hold_max barras sin resolverse
            if zi >= 0.0 or zi <= -z_salida or barras_en_pos >= hold_max:
                salidas_largo.iat[i] = True
                pos = 0
                barras_en_pos = 0

        elif pos == -1:
            barras_en_pos += 1
            if zi <= 0.0 or zi >= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iat[i] = True
                pos = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto