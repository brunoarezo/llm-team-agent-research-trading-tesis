"""Audita los parquets de `data/broker/` antes de aceptarlos.

Mide por símbolo: filas, rango, % de barras con volumen y cuántos valores
distintos toma, % de barras planas, hueco más largo. Y busca series duplicadas
(la lección de `mes`/`sp500`: contar dos veces el mismo archivo hace pasar por
diversificación lo que es una sola serie, decisions/0037).

Escribe `data/broker/_cobertura_ampliacion.csv`; el `_cobertura.csv` original de
la ingesta no se toca.

Sale con código 1 si falta un parquet, hay series duplicadas, un símbolo tiene
volumen dudoso (`pct_volumen` <= 95 o `valores_volumen` <= 100: un volumen
casi constante no sirve para una estrategia basada en volumen, decisions/0037)
o una serie termina más de 7 días antes que la más reciente (serie vieja: le
pasó a cuatro símbolos al ampliar el universo).
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd

from team_agent.data.market_data import DATA_ROOT


MIN_PCT_VOLUMEN = 95
MIN_VALORES_VOLUMEN = 100
MAX_DIAS_DE_ATRASO = 7


def medir(df: pd.DataFrame) -> dict:
    vol = df["volume"]
    plano = (df["open"] == df["high"]) & (df["high"] == df["low"]) & (df["low"] == df["close"])
    huecos = df.index.to_series().diff().dropna()
    return {
        "filas": len(df),
        "inicio": df.index[0],
        "fin": df.index[-1],
        "pct_volumen": round(float((vol > 0).mean() * 100), 1),
        "valores_volumen": int(vol.nunique()),
        "pct_planas": round(float(plano.mean() * 100), 1),
        "hueco_max_dias": round(float(huecos.max() / pd.Timedelta("1D")), 1) if len(huecos) else 0.0,
    }


def huella_serie(df: pd.DataFrame) -> tuple:
    """Longitud y unos cuantos cierres: barata y suficiente para ver un duplicado."""
    return (len(df), *df["close"].iloc[::5000].round(6).tolist())


def duplicadas(huellas: dict[str, tuple]) -> list[tuple[str, str]]:
    return [(a, b) for a, b in combinations(sorted(huellas), 2) if huellas[a] == huellas[b]]


def _problemas_de_calidad(tabla: pd.DataFrame) -> list[str]:
    """Volumen dudoso y series viejas, una línea por símbolo y motivo."""
    if tabla.empty:
        return []
    problemas = []
    for f in tabla.itertuples():
        if f.pct_volumen <= MIN_PCT_VOLUMEN or f.valores_volumen <= MIN_VALORES_VOLUMEN:
            problemas.append(f"{f.simbolo}: volumen dudoso ({f.pct_volumen}% de barras con volumen, "
                             f"{f.valores_volumen} valores distintos)")
    ultimo = tabla["fin"].max()
    for f in tabla.itertuples():
        atraso = (ultimo - f.fin) / pd.Timedelta("1D")
        if atraso > MAX_DIAS_DE_ATRASO:
            problemas.append(f"{f.simbolo}: serie vieja, termina {f.fin} ({atraso:.0f} días antes "
                             f"que la más reciente, {ultimo})")
    return problemas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--carpeta", type=Path, default=DATA_ROOT / "broker")
    ap.add_argument("--solo", nargs="*", default=None)
    a = ap.parse_args(argv)

    from team_agent.seguimiento.actualizar import simbolos_objetivo

    filas, huellas, faltan = [], {}, []
    for simbolo in a.solo or simbolos_objetivo():
        ruta = a.carpeta / f"{simbolo}.parquet"
        if not ruta.exists():
            faltan.append(simbolo)
            continue
        df = pd.read_parquet(ruta)
        filas.append({"simbolo": simbolo, **medir(df)})
        huellas[simbolo] = huella_serie(df)

    tabla = pd.DataFrame(filas)
    tabla.to_csv(a.carpeta / "_cobertura_ampliacion.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(tabla.to_string(index=False))
    if faltan:
        print(f"\n!! SIN PARQUET: {faltan}")
    pares = duplicadas(huellas)
    if pares:
        print(f"\n!! SERIES DUPLICADAS: {pares}")
    problemas = _problemas_de_calidad(tabla)
    for linea in problemas:
        print(f"!! {linea}")
    return 1 if (faltan or pares or problemas) else 0


if __name__ == "__main__":
    raise SystemExit(main())
