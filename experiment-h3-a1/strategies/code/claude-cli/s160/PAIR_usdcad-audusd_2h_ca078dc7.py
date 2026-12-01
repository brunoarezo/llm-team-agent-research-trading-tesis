import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ventana = int(ventana)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Spread = log(usdcad) + log(audusd): expone CAD vs AUD con el dolar
    # parcialmente cancelado (df_a = usdcad, df_b = audusd).
    spread = log_a + log_b

    spread_mean = spread.rolling(ventana).mean()
    spread_std = spread.rolling(ventana).std()
    zscore = (spread - spread_mean) / spread_std

    # Mediana movil de la desviacion (200 barras cerradas, sin mirar futuro)
    # para filtrar regimenes donde el residuo se ha apagado.
    std_median = spread_std.rolling(200, min_periods=20).median()
    vol_ok = (spread_std > std_median).astype(float)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "std_median": std_median,
            "vol_ok": vol_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ventana = int(ventana)
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    zscore = ind["zscore"]
    vol_ok = ind["vol_ok"] > 0.5

    idx = zscore.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    vol_vals = vol_ok.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(len(idx)):
        z = z_vals[i]
        vok = vol_vals[i]

        if np.isnan(z):
            continue

        if position == 0:
            if vok and z < -umbral_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vok and z > umbral_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(z) < umbral_salida or bars_in_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(z) < umbral_salida or bars_in_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto