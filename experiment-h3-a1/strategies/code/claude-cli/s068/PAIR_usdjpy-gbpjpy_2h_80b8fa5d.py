import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 120, "int"),
    "entrada_z": (1.0, 3.0, "float"),
    "salida_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entrada_z, salida_z, hold_max):
    ventana = int(ventana)

    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_spread = np.log(close_a) - np.log(close_b)

    # Media y desviación calculadas sobre barras estrictamente anteriores
    # a la actual (rolling sobre el histórico y luego shift(1)).
    media = log_spread.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = log_spread.rolling(window=ventana, min_periods=ventana).std(ddof=0).shift(1)

    valido = desv.notna() & (desv > 0)
    z_score = ((log_spread - media) / desv).where(valido)

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "media_spread": media,
            "desv_spread": desv,
            "z_score": z_score,
        },
        index=idx,
    )

    # Realineado con el marco original, sin escribir sobre arrays ajenos.
    out = out.reindex(df_a.index)
    return out


def generate_signals(df_a, df_b, ventana, entrada_z, salida_z, hold_max):
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, ventana, entrada_z, salida_z, hold_max)
    idx = ind.index
    z = ind["z_score"]

    entradas_largo_l = []
    salidas_largo_l = []
    entradas_corto_l = []
    salidas_corto_l = []

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(len(idx)):
        zt = z.iloc[i]

        e_largo = False
        s_largo = False
        e_corto = False
        s_corto = False

        if pd.isna(zt):
            # Sin ventana suficiente todavía: no se opera, pero si ya
            # había posición abierta seguimos contando barras de espera.
            if posicion != 0:
                barras_en_pos += 1
        elif posicion == 0:
            if zt < -entrada_z:
                e_largo = True
                posicion = 1
                barras_en_pos = 0
            elif zt > entrada_z:
                e_corto = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zt) < salida_z or barras_en_pos >= hold_max:
                s_largo = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zt) < salida_z or barras_en_pos >= hold_max:
                s_corto = True
                posicion = 0
                barras_en_pos = 0

        entradas_largo_l.append(e_largo)
        salidas_largo_l.append(s_largo)
        entradas_corto_l.append(e_corto)
        salidas_corto_l.append(s_corto)

    entradas_largo = pd.Series(entradas_largo_l, index=idx, dtype=bool).reindex(
        df_a.index, fill_value=False
    )
    salidas_largo = pd.Series(salidas_largo_l, index=idx, dtype=bool).reindex(
        df_a.index, fill_value=False
    )
    entradas_corto = pd.Series(entradas_corto_l, index=idx, dtype=bool).reindex(
        df_a.index, fill_value=False
    )
    salidas_corto = pd.Series(salidas_corto_l, index=idx, dtype=bool).reindex(
        df_a.index, fill_value=False
    )

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto