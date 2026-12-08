import numpy as np
import pandas as pd
import urllib.request
import json
import ssl
from scipy.stats import poisson

LIGAS = {
    "🏴󠁧󠁢󠁥󠁮󠁧󠁿 Premier League (Inglaterra 2026/27)": ("openfootball/football.json", "2026-27/en.1.json"),
    "🇺🇸 Major League Soccer (MLS 2026)": ("openfootball/world", "2026/us.1.json"),
    "🇫🇷 Ligue 1 (Francia 2026/27)": ("openfootball/football.json", "2026-27/fr.1.json"),
}

def datos_respaldo(liga):
    if "Premier" in liga:
        data = [
            ("Chelsea", "Liverpool", 3, 0), ("Arsenal", "Tottenham", 1, 1),
            ("Manchester City", "Brentford", 1, 1), ("Manchester United", "Coventry", 3, 1),
            ("Newcastle", "Sunderland", 0, 1), ("Aston Villa", "Crystal Palace", 3, 3),
            ("Fulham", "Everton", 2, 2), ("Nottingham Forest", "Brighton", 0, 0),
            ("Leeds United", "Ipswich Town", 2, 1), ("Bournemouth", "Hull City", 0, 2),
            ("Liverpool", "Sunderland", 2, 1), ("Manchester City", "Leeds United", 2, 0),
            ("Arsenal", "Brentford", 1, 1), ("Chelsea", "Crystal Palace", 2, 1),
        ]
    elif "MLS" in liga:
        data = [
            ("Inter Miami", "LA Galaxy", 3, 2), ("Columbus Crew", "FC Cincinnati", 2, 1),
            ("LAFC", "Seattle Sounders", 2, 0), ("New York Red Bulls", "NYCFC", 1, 1),
            ("Atlanta United", "Orlando City", 2, 2), ("Houston Dynamo", "Austin FC", 1, 0),
            ("Inter Miami", "Orlando City", 4, 1), ("LA Galaxy", "LAFC", 2, 3),
            ("FC Cincinnati", "New York Red Bulls", 2, 0), ("Seattle Sounders", "Portland Timbers", 1, 1),
        ]
    else:
        data = [
            ("Paris Saint-Germain", "Marseille", 3, 1), ("Monaco", "Lyon", 2, 1),
            ("Lille", "Nice", 1, 1), ("Lens", "Rennes", 2, 0),
            ("Brest", "Strasbourg", 1, 0), ("Marseille", "Monaco", 2, 2),
            ("Lyon", "Lille", 1, 2), ("Paris Saint-Germain", "Nice", 3, 0),
            ("Rennes", "Brest", 1, 1), ("Nice", "Lens", 0, 1),
        ]
    return pd.DataFrame(data, columns=["Local", "Visita", "GolesLocal", "GolesVisita"])

def cargar_datos_online(repo, archivo):
    espejos = [
        f"https://githubusercontent.com{repo}/master/{archivo}",
        f"https://jsdelivr.net{repo}@master/{archivo}",
        f"https://githack.com{repo}/master/{archivo}"
    ]
    contexto_ssl = ssl._create_unverified_context()
    for url in espejos:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20, context=contexto_ssl) as response:
                data = json.loads(response.read().decode("utf-8"))
            partidos = [
                {"Local": m["team1"], "Visita": m["team2"], "GolesLocal": int(m["score"]["ft"][0]), "GolesVisita": int(m["score"]["ft"][1])}
                for m in data.get("matches", []) if m.get("score", {}).get("ft") and len(m["score"]["ft"]) == 2
            ]
            if partidos:
                return pd.DataFrame(partidos)
        except Exception:
            continue
    raise Exception("Sin conexión")

def calcular_elo(df, k=24, ventaja_elo=45):
    equipos = set(df["Local"]).union(set(df["Visita"]))
    elo = {eq: 1500.0 for eq in equipos}
    for _, row in df.iterrows():
        loc, vis, gl, gv = row["Local"], row["Visita"], row["GolesLocal"], row["GolesVisita"]
        exp_loc = 1 / (1 + 10 ** ((elo[vis] - (elo[loc] + ventaja_elo)) / 400))
        res_loc = 1.0 if gl > gv else (0.5 if gl == gv else 0.0)
        margen = np.log(abs(gl - gv) + 1) if gl != gv else 1.0
        cambio = k * margen * (res_loc - exp_loc)
        elo[loc] += cambio
        elo[vis] -= cambio
    return elo

def calcular_partido(df, equipo_local, equipo_visita, elos, ventaja_local, peso_elo, decaimiento, rho):
    n = len(df)
    df_calc = df.copy()
    df_calc["Peso"] = np.exp(-decaimiento * (n - 1 - np.arange(n)))
    prom_liga = (np.average(df_calc["GolesLocal"], weights=df_calc["Peso"]) + np.average(df_calc["GolesVisita"], weights=df_calc["Peso"])) / 2.0

    def fuerza(eq):
        p = df_calc[(df_calc["Local"] == eq) | (df_calc["Visita"] == eq)]
        if p.empty: return 1.0, 1.0
        gf = np.where(p["Local"] == eq, p["GolesLocal"], p["GolesVisita"])
        gc = np.where(p["Local"] == eq, p["GolesVisita"], p["GolesLocal"])
        w = p["Peso"].values
        return ((np.sum(gf * w) + 4.0 * prom_liga) / (np.sum(w) + 4.0)) / prom_liga, ((np.sum(gc * w) + 4.0 * prom_liga) / (np.sum(w) + 4.0)) / prom_liga

    at_l, df_l = fuerza(equipo_local)
    at_v, df_v = fuerza(equipo_visita)
    factor_elo = 10 ** (((elos[equipo_local] - elos[equipo_visita]) / 400.0) * (peso_elo / 100.0))

    lam_loc = at_l * df_v * prom_liga * np.sqrt(ventaja_local) * np.sqrt(factor_elo)
    lam_vis = (at_v * df_l * prom_liga) / (np.sqrt(ventaja_local) * np.sqrt(factor_elo))

    matriz = np.array([[poisson.pmf(i, lam_loc) * poisson.pmf(j, lam_vis) for j in range(7)] for i in range(7)])
    matriz[0, 0] *= max(0, 1 - (lam_loc * lam_vis * rho))
    matriz[1, 0] *= max(0, 1 + (lam_vis * rho))
    matriz[0, 1] *= max(0, 1 + (lam_loc * rho))
    matriz[1, 1] *= max(0, 1 - rho)
    return matriz / np.sum(matriz), lam_loc, lam_vis