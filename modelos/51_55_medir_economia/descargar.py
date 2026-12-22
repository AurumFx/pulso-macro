"""Baja los datos que usa medir_economia.py. Todos son oficiales o abiertos y no piden clave."""
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pulso import fuentes  # noqa: E402

UA = {"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)", "Content-Type": "application/json"}
INDEED = "https://raw.githubusercontent.com/hiring-lab/job_postings_tracker/master"
URLS = {
    "kei.csv": fuentes.OCDE.replace("startPeriod=1999-01", "startPeriod=1995-01"),
    "bea1.json": "https://api.db.nomics.world/v22/series/BEA/NIPA-T20600/A034RC-M?observations=1",
    "jolts.json": "https://api.db.nomics.world/v22/series/BLS/jt/JTS000000000000000JOL?observations=1",
    "ap2y.csv": "https://www.ons.gov.uk/generator?format=csv&uri=/employmentandlabourmarket/peopleinwork/employmentandemployeetypes/timeseries/ap2y/unem",
    **{f"ind_{k}.csv": f"{INDEED}/{k}/aggregate_job_postings_{k}.csv" for k in ("US", "CA", "GB")},
}


def bajar(url, cuerpo=None):
    with urllib.request.urlopen(urllib.request.Request(url, data=cuerpo, headers=UA), timeout=180) as r:
        return r.read()


if __name__ == "__main__":
    fuentes.comercio(guardar="cpb.xlsx")
    for nombre, url in URLS.items():
        Path(nombre).write_bytes(bajar(url))
        print(nombre)
    peticion = [{"productId": 14100432, "coordinate": "1.1.0.0.0.0.0.0.0.0", "latestN": 300}]
    Path("ca.json").write_bytes(bajar("https://www150.statcan.gc.ca/t1/wds/rest/getDataFromCubePidCoordAndLatestNPeriods", json.dumps(peticion).encode()))
    print("Listo. Ahora: python3 medir_economia.py")
