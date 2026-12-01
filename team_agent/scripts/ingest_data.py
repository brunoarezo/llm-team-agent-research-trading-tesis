"""Ingesta de datos de mercado: .txt de origen -> parquet en data/.

Fuente y procedencia: decisions/0010. Dukascopy es la fuente oficial del
experimento (reproducible por terceros) y el broker es el control de robustez.
Ambos corpus vienen ya descargados y en el mismo formato.

FORMATO DE ORIGEN
    Date,Time,Open,High,Low,Close,Up,Down
    05/10/2018,12:10,1314.73,1315.05,1314.62,1315.04,1112,0
    Fecha en MM/DD/YYYY. Barras de 5 minutos. `Up`/`Down` son conteos de ticks
    al alza y a la baja; el volumen es su suma.

ZONA HORARIA — IMPORTANTE
    Los timestamps NO son UTC. Ambos corpus están en hora del broker IC Markets
    (Nueva York + 7 h, es decir GMT+2 en invierno y GMT+3 en verano, atado al
    DST de EE.UU.). Dukascopy publica en UTC y el script de descarga original ya
    aplicó la conversión, precisamente para que los dos corpus sean
    intercambiables. Cualquier estrategia anclada a sesión (ORB, aperturas,
    cierres) depende de esta convención.

VOLUMEN — LIMITACIÓN CONOCIDA (decisions/0010)
    En Dukascopy el volumen solo es utilizable en pares FX y plata. En índices,
    oro y energía es prácticamente nulo (máximos de 1-17 ticks por barra de 5
    minutos), así que las estrategias basadas en volumen no son construibles
    sobre esos activos. Este script lo mide y lo reporta por instrumento.

Uso:
    python -m team_agent.scripts.ingest_data --source dukascopy
    python -m team_agent.scripts.ingest_data --source broker
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Corpus de origen (decisions/0010). Se leen desde su ubicación original y se
# convierten; no se duplican los .txt.
PREVIEW_ROOT = Path(r"C:\Users\Usuario\Desktop\LLM-trading\generador-trading-claude-code")
SOURCE_DIRS = {
    "dukascopy": PREVIEW_ROOT / "data" / "activos" / "dukascopy",
    "broker": PREVIEW_ROOT / "data" / "activos",
}

DEST_ROOT = Path(__file__).resolve().parents[2] / "data"

COLUMNS = ["Date", "Time", "Open", "High", "Low", "Close", "Up", "Down"]

# Umbral por debajo del cual consideramos que un instrumento no tiene volumen
# utilizable: mediana de ticks por barra en las barras con actividad.
VOLUME_USABLE_MEDIAN = 20


def load_txt(path: Path) -> pd.DataFrame:
    """Lee un .txt de origen y devuelve un DataFrame indexado por timestamp."""
    df = pd.read_csv(
        path,
        header=0,
        names=COLUMNS,
        dtype={
            "Date": "string",
            "Time": "string",
            "Open": "float64",
            "High": "float64",
            "Low": "float64",
            "Close": "float64",
            "Up": "int64",
            "Down": "int64",
        },
    )
    ts = pd.to_datetime(df["Date"] + " " + df["Time"], format="%m/%d/%Y %H:%M")
    out = pd.DataFrame(
        {
            "open": df["Open"].to_numpy(),
            "high": df["High"].to_numpy(),
            "low": df["Low"].to_numpy(),
            "close": df["Close"].to_numpy(),
            "volume": (df["Up"] + df["Down"]).to_numpy(),
        },
        index=pd.Index(ts, name="timestamp"),
    )
    return out.sort_index()


def flat_bars(df: pd.DataFrame) -> pd.Series:
    """Barras con open=high=low=close.

    Son periodos sin negociación que la fuente rellenó hacia adelante. Un
    porcentaje bajo y estable es normal (fines de semana, madrugadas); un
    porcentaje alto indica que ese tramo no es histórico real y backtestear
    sobre él produce operaciones ficticias.
    """
    return (
        (df["open"] == df["high"])
        & (df["high"] == df["low"])
        & (df["low"] == df["close"])
    )


def describe(symbol: str, df: pd.DataFrame) -> dict:
    """Estadísticas de cobertura, volumen y calidad."""
    nonzero = df.loc[df["volume"] > 0, "volume"]
    median_vol = float(nonzero.median()) if len(nonzero) else 0.0
    return {
        "symbol": symbol,
        "rows": len(df),
        "start": df.index[0].date().isoformat(),
        "end": df.index[-1].date().isoformat(),
        "pct_bars_with_volume": round(100 * len(nonzero) / len(df), 1) if len(df) else 0.0,
        "median_volume": round(median_vol, 1),
        "volume_usable": median_vol >= VOLUME_USABLE_MEDIAN,
        "pct_flat_bars": round(100 * float(flat_bars(df).mean()), 1),
    }


def annual_quality(symbol: str, df: pd.DataFrame) -> pd.DataFrame:
    """Calidad año a año, para elegir la fecha de inicio utilizable por activo."""
    flat = flat_bars(df)
    year = df.index.year
    out = pd.DataFrame(
        {
            "rows": flat.groupby(year).size(),
            "pct_flat": flat.groupby(year).mean().mul(100).round(1),
            "pct_with_volume": (df["volume"] > 0).groupby(year).mean().mul(100).round(1),
        }
    )
    out.insert(0, "symbol", symbol)
    return out.reset_index(names="year")


def ingest(source: str) -> pd.DataFrame:
    src_dir = SOURCE_DIRS[source]
    if not src_dir.is_dir():
        raise FileNotFoundError(f"No existe el directorio de origen: {src_dir}")

    dest_dir = DEST_ROOT / source
    dest_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in src_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"Sin archivos .txt en {src_dir}")

    report, quality = [], []
    for path in files:
        symbol = path.stem.lower()
        df = load_txt(path)
        df.to_parquet(dest_dir / f"{symbol}.parquet", compression="zstd")
        stats = describe(symbol, df)
        report.append(stats)
        quality.append(annual_quality(symbol, df))
        flag = "vol OK " if stats["volume_usable"] else "SIN VOL"
        print(
            f"  {symbol:<12} {stats['rows']:>9,} barras  "
            f"{stats['start']} -> {stats['end']}  {flag}  "
            f"planas {stats['pct_flat_bars']:>4.1f}%"
        )

    pd.concat(quality, ignore_index=True).to_csv(dest_dir / "_calidad_anual.csv", index=False)
    return pd.DataFrame(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=sorted(SOURCE_DIRS))
    args = parser.parse_args()

    print(f"Ingestando corpus '{args.source}' desde {SOURCE_DIRS[args.source]}")
    report = ingest(args.source)

    dest_dir = DEST_ROOT / args.source
    report.to_csv(dest_dir / "_cobertura.csv", index=False)

    usable = int(report["volume_usable"].sum())
    print(
        f"\n{len(report)} instrumentos -> {dest_dir}"
        f"\nVolumen utilizable en {usable} de {len(report)}"
        f"\nReporte de cobertura: {dest_dir / '_cobertura.csv'}"
    )


if __name__ == "__main__":
    main()
