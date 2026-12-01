"""Baja los datos y resultados de la tesis desde la release de GitHub y los descomprime en su lugar.

Los precios, las bases SQLite, las series de los backtests y las transcripciones pesan unos 4,3 GB y
no van en el repositorio de git: se publican como archivos .zip adjuntos a la release (ver
datos_release.json). Este script los baja, verifica su SHA-256 y los descomprime en la raíz del repo,
con las mismas rutas que esperan los scripts. Solo usa la librería estándar de Python.

Uso:
  python descargar_datos.py                 # todo (unos 4,3 GB)
  python descargar_datos.py --lista         # muestra los grupos disponibles
  python descargar_datos.py precios mesa-h2-h3   # solo esos grupos
"""
import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
MANIFIESTO = json.loads((RAIZ / "datos_release.json").read_text(encoding="utf-8"))
DESCARGAS = RAIZ / ".descargas"


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def bajar(archivo):
    destino = DESCARGAS / archivo["nombre"]
    if destino.exists() and sha256(destino) == archivo["sha256"]:
        print(f"  {archivo['nombre']}: ya estaba descargado")
        return destino
    url = MANIFIESTO["url_base"] + archivo["nombre"]
    parcial = destino.with_suffix(".parcial")
    with urllib.request.urlopen(url) as r, open(parcial, "wb") as f:
        total, hecho = archivo["bytes"], 0
        for bloque in iter(lambda: r.read(1 << 20), b""):
            f.write(bloque)
            hecho += len(bloque)
            print(f"\r  {archivo['nombre']}: {hecho / 1e6:,.0f} de {total / 1e6:,.0f} MB", end="", flush=True)
    print()
    if sha256(parcial) != archivo["sha256"]:
        parcial.unlink()
        sys.exit(f"El SHA-256 de {archivo['nombre']} no coincide: la descarga quedó incompleta. Volvé a correr el script.")
    parcial.replace(destino)
    return destino


def descomprimir(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        for nombre in z.namelist():
            ruta = (RAIZ / nombre).resolve()
            if RAIZ not in ruta.parents:
                sys.exit(f"Ruta fuera del repositorio en {zip_path.name}: {nombre}")
        z.extractall(RAIZ)
        print(f"  {zip_path.name}: {len(z.namelist())} archivos descomprimidos")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    grupos =sorted({a["grupo"] for a in MANIFIESTO["archivos"]})
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grupos", nargs="*", help=f"grupos a bajar: {', '.join(grupos)} (por defecto, todos)")
    ap.add_argument("--lista", action="store_true", help="muestra los grupos y su tamaño")
    a = ap.parse_args()
    if desconocidos := set(a.grupos) - set(grupos):
        ap.error(f"grupos desconocidos: {', '.join(sorted(desconocidos))}; los disponibles son {', '.join(grupos)}")
    if a.lista:
        for x in MANIFIESTO["archivos"]:
            print(f"{x['grupo']:16} {x['nombre']:28} {x['bytes'] / 1e9:5.2f} GB  {x['descripcion']}")
        return
    elegidos = [x for x in MANIFIESTO["archivos"] if not a.grupos or x["grupo"] in a.grupos]
    DESCARGAS.mkdir(exist_ok=True)
    for x in elegidos:
        descomprimir(bajar(x))
    print("Listo. Los .zip quedan en .descargas/; se pueden borrar.")


if __name__ == "__main__":
    main()
