import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_ancla": (250, 750, "int"),
    "ventana_z": (40, 120, "int"),
    "umbral_z": (1.5, 2.0, "float"),
    "hold_max": (10, 60, "int"),
    "z_stop": (3.5, 4.5, "float"),
}


def _alineado(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx].sort_index()
    b = df_b.loc[idx].sort_index()
    return a, b, idx


def indicators(df_a, df_b, ventana_ancla, umbral_z, ventana_z, hold_max, z_stop):
    a, b, idx = _alineado(df_a, df_b)

    s = np.log(a["close"]) - np.log(b["close"])

    min_periodos_nivel = max(2, ventana_ancla // 2)
    nivel = s.rolling(window=ventana_ancla, min_periods=min_periodos_nivel).mean()

    resid = s - nivel
    min_periodos_disp = max(2, ventana_z // 2)
    dispersion = resid.rolling(window=ventana_z, min_periods=min_periodos_disp).std()

    z = resid / dispersion.replace(0.0, np.nan)

    hora = pd.Series(idx.hour, index=idx)
    en_solape = (hora >= 12) & (hora <= 19)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["nivel"] = nivel
    out["dispersion"] = dispersion
    out["z"] = z
    out["en_solape"] = en_solape
    return out


def generate_signals(df_a, df_b, ventana_ancla, umbral_z, ventana_z, hold_max, z_stop):
    ind = indicators(df_a, df_b, ventana_ancla, umbral_z, ventana_z, hold_max, z_stop)
    idx = ind.index
    z = ind["z"]
    en_solape = ind["en_solape"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna()

    # Señales crudas de entrada, sujetas al filtro de solape horario
    cond_largo = valido & en_solape & (z < -umbral_z)
    cond_corto = valido & en_solape & (z > umbral_z)

    z_vals = z.values
    valido_vals = valido.values
    cond_largo_vals = cond_largo.values
    cond_corto_vals = cond_corto.values

    n = len(idx)
    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if estado == 0:
            if cond_largo_vals[i]:
                estado = 1
                barras_en_pos = 0
                ent_l[i] = True
            elif cond_corto_vals[i]:
                estado = -1
                barras_en_pos = 0
                ent_c[i] = True
        else:
            barras_en_pos += 1
            zc = z_vals[i]
            zc_valido = valido_vals[i]

            salir = False
            if zc_valido:
                if estado == 1 and zc >= 0.0:
                    salir = True
                elif estado == -1 and zc <= 0.0:
                    salir = True
                elif abs(zc) >= z_stop:
                    salir = True

            if not salir and barras_en_pos >= hold_max:
                salir = True

            if salir:
                if estado == 1:
                    sal_l[i] = True
                else:
                    sal_c[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto