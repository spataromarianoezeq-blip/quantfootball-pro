import streamlit as st
import numpy as np
import pandas as pd
from motor_futbol import LIGAS, datos_respaldo, cargar_datos_online, calcular_elo, calcular_partido

st.set_page_config(page_title="QuantFootball Pro", page_icon="⚽", layout="wide")
st.title("⚽ QuantFootball Pro: Dixon-Coles, Elo & Monte Carlo")

st.sidebar.header("1. Competición")
liga_elegida = st.sidebar.selectbox("Liga", list(LIGAS.keys()))
modo = st.sidebar.radio("Fuente:", ["🌐 En vivo (Online)", "⚡ Respaldo rápido (Offline)"])

repo, archivo = LIGAS[liga_elegida]
if modo == "🌐 En vivo (Online)":
    try:
        df = cargar_datos_online(repo, archivo)
        st.sidebar.success(f"✅ {len(df)} partidos cargados")
    except Exception:
        st.warning(f"⚠️ Usando respaldo local de {liga_elegida}.")
        df = datos_respaldo(liga_elegida)
else:
    df = datos_respaldo(liga_elegida)

equipos = sorted(list(set(df["Local"]).union(set(df["Visita"]))))
st.sidebar.header("2. Partido")
eq_loc = st.sidebar.selectbox("Local", equipos, index=0)
eq_vis = st.sidebar.selectbox("Visitante", equipos, index=1 if len(equipos) > 1 else 0)

st.sidebar.header("3. Calibración")
v_loc = st.sidebar.slider("Ventaja Localía", 1.00, 1.30, 1.12, 0.01)
p_elo = st.sidebar.slider("Influencia Elo (%)", 0, 50, 20, 5)
dec = st.sidebar.slider("Decaimiento Racha", 0.0, 0.05, 0.015, 0.005)
rho = st.sidebar.slider("Factor Dixon-Coles (ρ)", -0.15, 0.05, -0.06, 0.01)

elos = calcular_elo(df)
tab1, tab2, tab3 = st.tabs(["📊 Simulador", "🏆 Ranking Elo", "📁 Partidos"])

with tab1:
    if eq_loc == eq_vis:
        st.warning("⚠️ Elegí dos equipos distintos.")
    else:
        matriz, lam_l, lam_v = calcular_partido(df, eq_loc, eq_vis, elos, v_loc, p_elo, dec, rho)
        p1, px, p2 = np.sum(np.tril(matriz, -1)), np.sum(np.diag(matriz)), np.sum(np.triu(matriz, 1))
        o25 = 1 - sum(matriz[i, j] for i in range(7) for j in range(7) if i + j <= 2)
        btts = sum(matriz[i, j] for i in range(1, 7) for j in range(1, 7))

        st.subheader(f"{eq_loc} (Elo {elos[eq_loc]:.0f}) vs {eq_vis} (Elo {elos[eq_vis]:.0f})")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(f"Gana {eq_loc}", f"{p1*100:.1f}%", f"xG: {lam_l:.2f}")
        c2.metric("Empate (X)", f"{px*100:.1f}%")
        c3.metric(f"Gana {eq_vis}", f"{p2*100:.1f}%", f"xG: {lam_v:.2f}")
        c4.metric("Más de 2.5 Goles", f"{o25*100:.1f}%")
        c5.metric("Ambos Anotan", f"{btts*100:.1f}%")

        col1, col2 = st.columns([1.2, 1])
        with col1:
            st.subheader("🎯 Marcador Exacto (%)")
            df_m = pd.DataFrame(matriz * 100, index=[f"{eq_loc} {i}" for i in range(7)], columns=[f"{eq_vis} {j}" for j in range(7)])
            st.dataframe(df_m.style.format("{:.2f}%").background_gradient(cmap="Blues"))
        with col2:
            st.subheader("📐 Cuotas Justas")
            mercados = [(f"1 ({eq_loc})", p1), ("Empate (X)", px), (f"2 ({eq_vis})", p2), ("Doble 1X", p1+px), ("Doble X2", px+p2), ("Over 2.5", o25), ("Ambos Anotan", btts)]
            st.dataframe(pd.DataFrame([{"Mercado": m, "Prob": f"{p*100:.1f}%", "Cuota": f"{1/p:.2f}" if p > 0.01 else "-"} for m, p in mercados]), hide_index=True, use_container_width=True)

        np.random.seed(42)
        s_l, s_v = np.random.poisson(lam_l, 50000), np.random.poisson(lam_v, 50000)
        st.subheader("🎲 Simulación Monte Carlo (50.000 partidos)")
        st.bar_chart(pd.DataFrame({eq_loc: pd.Series(s_l).value_counts(normalize=True).sort_index()*100, eq_vis: pd.Series(s_v).value_counts(normalize=True).sort_index()*100}).fillna(0).head(6))

with tab2:
    st.dataframe(pd.DataFrame([{"Pos": i+1, "Equipo": e, "Elo": round(v, 1)} for i, (e, v) in enumerate(sorted(elos.items(), key=lambda x: x[1], reverse=True))]), hide_index=True, use_container_width=True)

with tab3:
    st.dataframe(df.tail(30), use_container_width=True)