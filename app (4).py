import sqlite3
from datetime import datetime
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
from PIL import Image

from smart_features import (
    get_ethiopian_time_and_season,
    fetch_microclimate_weather,
    auto_match_or_register_plot,
    is_soil_image,
    analyze_soil_photo,
    diagnose_plant_disease,
    ask_agronomist_chat,
    HybridSmartIrrigationAgent,
    FieldPercept,
    CROP_PROFILES,
    SOIL_RETENTION,
)

st.set_page_config(
    page_title="Debre Tabor & Fogera Smart Irrigation AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
        max-width: 1120px;
    }
    .stButton > button {
        width: 100%;
        border-radius: 12px;
        min-height: 48px;
        font-weight: 600;
        font-size: 16px;
    }
    .app-banner {
        background: linear-gradient(135deg, #1b5e20, #2e7d32);
        color: white;
        padding: 16px 20px;
        border-radius: 14px;
        margin-bottom: 14px;
    }
    .app-banner h2 {
        margin: 0;
        font-size: 1.4rem;
    }
    .app-banner p {
        margin: 4px 0 0 0;
        font-size: 0.9rem;
        opacity: 0.92;
    }
    .card-box {
        background-color: #f8faf8;
        border: 1px solid #dcedc8;
        border-radius: 12px;
        padding: 14px;
        margin-bottom: 12px;
    }
    .plot-pill {
        background-color: #e8f5e9;
        border-left: 5px solid #2e7d32;
        padding: 10px 14px;
        border-radius: 8px;
        margin-bottom: 12px;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DB_PATH = "irrigation_agent.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS farmers (
            phone TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            pin TEXT NOT NULL,
            farming_type TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS farmer_plots (
            plot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_phone TEXT NOT NULL,
            plot_label TEXT NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            elevation REAL NOT NULL,
            climate_zone TEXT NOT NULL,
            soil_type TEXT,
            last_used TEXT NOT NULL
        )
        """
    )
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS advisory_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_label TEXT,
            plot_info TEXT,
            farming_type TEXT,
            soil_type TEXT,
            moisture_status TEXT,
            crop_advice TEXT,
            hazard_alert TEXT,
            fertilizer_advice TEXT,
            action_decision TEXT,
            timestamp TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def log_advisory(
    farmer_label,
    plot_info,
    farming_type,
    soil_type,
    moisture_status,
    crop_advice,
    hazard_alert,
    fertilizer_advice,
    action_decision,
):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO advisory_logs (
            farmer_label, plot_info, farming_type, soil_type, moisture_status,
            crop_advice, hazard_alert, fertilizer_advice, action_decision, timestamp
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            farmer_label,
            plot_info,
            farming_type,
            soil_type,
            moisture_status,
            crop_advice,
            hazard_alert,
            fertilizer_advice,
            action_decision,
            datetime.now().strftime("%Y-%m-%d %H:%M"),
        ),
    )
    conn.commit()
    conn.close()


init_db()


@st.cache_resource
def load_ai_agent():
    return HybridSmartIrrigationAgent()


ai_agent = load_ai_agent()

if "current_user" not in st.session_state:
    st.session_state.current_user = {"name": "Guest Farmer / እንግዳ ገበሬ", "phone": "default_farmer"}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "auto_lat" not in st.session_state:
    st.session_state.auto_lat = 11.85
if "auto_lon" not in st.session_state:
    st.session_state.auto_lon = 38.01
if "gps_detected" not in st.session_state:
    st.session_state.gps_detected = False

# Silent Auto-GPS JavaScript Injector (Zero effort for farmer)
query_params = st.query_params
if "lat" in query_params and "lon" in query_params:
    try:
        st.session_state.auto_lat = float(query_params["lat"])
        st.session_state.auto_lon = float(query_params["lon"])
        st.session_state.gps_detected = True
    except ValueError:
        pass
elif not st.session_state.gps_detected:
    components.html(
        """
        <script>
        if (navigator.geolocation) {
            navigator.geolocation.getCurrentPosition(
                function(pos) {
                    const lat = pos.coords.latitude.toFixed(5);
                    const lon = pos.coords.longitude.toFixed(5);
                    const url = new URL(window.parent.location.href);
                    if (!url.searchParams.has('lat')) {
                        url.searchParams.set('lat', lat);
                        url.searchParams.set('lon', lon);
                        window.parent.history.replaceState({}, '', url);
                    }
                },
                function(err) { console.log("GPS fallback active"); },
                {enableHighAccuracy: true, timeout: 5000}
            );
        }
        </script>
        """,
        height=0,
    )

# Ethiopian Time & Season Intelligence
time_season = get_ethiopian_time_and_season()

# Header + Top Language Selector
top_col1, top_col2 = st.columns([3, 1])
with top_col1:
    st.markdown(
        f"""
        <div class="app-banner">
            <h2>🌱 Debre Tabor & Fogera Smart Irrigation AI</h2>
            <p>⏰ {time_season['time_str']} | 🗓️ {time_season['season_am']} ({time_season['season_en']})</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with top_col2:
    lang_mode = st.selectbox(
        "ቋንቋ / Language",
        ["Bilingual (አማርኛ + English)", "አማርኛ ብቻ (Amharic)", "English Only"],
        index=0,
    )

# Fetch Microclimate & Elevation for current GPS
weather_data = fetch_microclimate_weather(st.session_state.auto_lat, st.session_state.auto_lon)

# Autonomous Multi-Plot Matching & Selection
farmer_id = st.session_state.current_user["phone"]
active_plot, all_plots = auto_match_or_register_plot(
    DB_PATH,
    farmer_id,
    st.session_state.auto_lat,
    st.session_state.auto_lon,
    weather_data["elevation"],
    weather_data["climate_zone_am"],
)

# If farmer is at home and has multiple plots, allow 1-tap switching
if len(all_plots) > 1:
    plot_options = {
        f"{p['plot_label']} ({p['climate_zone']} - {p['elevation']:.0f}m)": p for p in all_plots
    }
    default_idx = 0
    for idx, p in enumerate(all_plots):
        if p["plot_id"] == active_plot["plot_id"]:
            default_idx = idx
            break
    selected_plot_key = st.selectbox(
        "📍 የእርስዎ ማሳዎች (Agent-ኡ የለያቸው ማሳዎች / Your Registered Plots)",
        list(plot_options.keys()),
        index=default_idx,
    )
    active_plot = plot_options[selected_plot_key]
    if (
        abs(active_plot["lat"] - st.session_state.auto_lat) > 0.002
        or abs(active_plot["lon"] - st.session_state.auto_lon) > 0.002
    ):
        weather_data = fetch_microclimate_weather(active_plot["lat"], active_plot["lon"])

st.markdown(
    f"""
    <div class="plot-pill">
        🤖 <b>የAgent-ኡ የማሳ መለያ (Autonomous Plot Context):</b> <b>{active_plot['plot_label']}</b> |
        🏔️ ከፍታ (Elevation): <b>{weather_data['elevation']:.0f} ሜትር</b> |
        🌡️ የአየር ቀጠና: <b>{weather_data['climate_zone_am']}</b>
    </div>
    """,
    unsafe_allow_html=True,
)

# Main Navigation Tabs
tab_mobile, tab_doctor, tab_chat, tab_dashboard, tab_account = st.tabs([
    "💧 መስኖ እና አፈር (Irrigation & Soil)",
    "🌿 የሰብል በሽታ መመርመሪያ (Plant Doctor)",
    "💬 ባለሙያ ጠይቅ (AI Chat)",
    "📊 ዳሽቦርድ (7-Day Simulation)",
    "👤 መለያና ባለሙያ (Account/Admin)",
])

# ==============================================================================
# TAB 1: MOBILE IRRIGATION & SOIL ADVISOR
# ==============================================================================
with tab_mobile:
    w1, w2, w3, w4 = st.columns(4)
    w1.metric("🌡️ የአሁኑ / የቀን ከፍተኛ", f"{weather_data['temp_c']}° / {weather_data['max_temp_c']}°C")
    w2.metric("❄️ ዝቅተኛ ሙቀት (Min)", f"{weather_data['min_temp_c']} °C")
    w3.metric("🌧️ የዛሬ ዝናብ (Rain)", f"{weather_data['rain_forecast_mm']} mm")
    w4.metric("🌦️ የ5 ቀን ዝናብ (5-Day)", f"{weather_data['rain_5d_mm']} mm")

    st.info(f"🕒 **የሰዓት ግንዛቤ (Time-of-Day Advice):** {time_season['time_advice_am']}")

    st.markdown("### 1️⃣ የእርሻ ሁኔታ ይምረጡ (Select Farm Details)")
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        farming_type = st.radio(
            "የእርሻ ዓይነት / Farming Type",
            ["Irrigated (መስኖ)", "Rainfed (በዝናብ የሚለማ)"],
        )
    with m_col2:
        crop = st.selectbox(
            "ሰብል / Crop",
            list(CROP_PROFILES.keys()),
        )
    with m_col3:
        stage = st.selectbox(
            "የእድገት ደረጃ / Growth Stage",
            ["Initial", "Development", "Mid-Season", "Late-Season"],
            index=2,
        )

    is_irrigated = farming_type.startswith("Irrigated")

    st.markdown("### 2️⃣ የአፈር ፎቶ ያንሱ ወይም በእጅ ይምረጡ (Soil Photo / Manual)")
    input_method = st.radio(
        "መረጃ መስጫ መንገድ / Input Method",
        ["📷 የአፈር ፎቶ አንሳ (Camera/Upload)", "🎚️ ያለ ፎቶ በእጅ መሙላት (Manual Input)"],
        horizontal=True,
    )

    soil_key = "black"
    soil_label = SOIL_RETENTION["black"]["label_am"]
    est_moisture = 32.0
    crop_rec_text = "ጤፍ፣ ሽምብራ፣ ስንዴ፣ ምስር፣ ሩዝ"

    if input_method.startswith("📷"):
        cam_tab, up_tab = st.tabs(["📸 በስልክ ካሜራ አንሳ", "🖼️ ከጋለሪ ምረጥ"])
        img_file = None
        with cam_tab:
            c_img = st.camera_input("የእርሻውን አፈር ብቻ በቅርበት ያንሱ", key="soil_cam")
            if c_img:
                img_file = c_img
        with up_tab:
            u_img = st.file_uploader("የአፈር ፎቶ ይምረጡ", type=["jpg", "jpeg", "png"], key="soil_up")
            if u_img:
                img_file = u_img

        if img_file is not None:
            pil_img = Image.open(img_file)
            st.image(pil_img, caption="የተነሳው የአፈር ፎቶ / Captured Soil Image", width=250)

            valid_soil, soil_conf = is_soil_image(pil_img)
            if not valid_soil:
                st.error(
                    "🚫 **የተሳሳተ ፎቶ (Not a Soil Image):** ያስገቡት ፎቶ አፈር አይመስልም (ቅጠል፣ ሰማይ ወይም ሌላ ነገር ሊሆን ይችላል)። "
                    "የሰብል ቅጠል በሽታ ለመመርመር ከፈለጉ ከላይ **'🌿 የሰብል በሽታ መመርመሪያ'** የሚለውን ታብ ይጠቀሙ።"
                )
                st.stop()

            vision_res = analyze_soil_photo(pil_img)
            soil_key = vision_res["soil_key"]
            soil_label = vision_res["soil_am"]
            est_moisture = vision_res["est_moisture"]
            crop_rec_text = f"{vision_res['crops_am']} ({vision_res['crops_en']})"

            st.success(f"🔍 **የተለየ አፈር:** {soil_label} | **እርጥበት:** {vision_res['moist_am']} ({est_moisture:.0f}%)")

            if vision_res["uncertain"]:
                feel = st.radio(
                    "🤔 የፎቶው ብርሃን መካከለኛ ስለሆነ አፈሩን በእጅዎ ሲነኩት ምን ይመስላል?",
                    ["ደረቅና የሚፈረፈር (Dry)", "መካከለኛ እርጥብ (Moist)", "በጣም እርጥብና የሚያጣብቅ (Wet)"],
                    horizontal=True,
                )
                if "Dry" in feel:
                    est_moisture = 22.0
                elif "Moist" in feel:
                    est_moisture = 36.0
                else:
                    est_moisture = 52.0
    else:
        q1, q2 = st.columns(2)
        with q1:
            s_choice = st.selectbox(
                "የአፈር ዓይነት / Soil Type",
                ["black - ጥቁር ዋልካ (Black Vertisol)", "red - ቀይ አፈር (Red Nitisol)", "brown - ቡናማ አፈር (Brown Loam)"],
            )
            soil_key = s_choice.split(" - ")[0]
            soil_label = SOIL_RETENTION[soil_key]["label_am"]
        with q2:
            est_moisture = st.slider("የአፈር እርጥበት መጠን (%) / Soil Moisture %", 10, 65, 30)

    st.session_state["last_context"] = {
        "plot": active_plot["plot_label"],
        "elevation": weather_data["elevation"],
        "climate_zone": weather_data["climate_zone_am"],
        "season": time_season["season_am"],
        "time_period": time_season["period"],
        "soil": soil_label,
        "moisture": est_moisture,
        "crop": crop,
        "temp_c": weather_data["temp_c"],
        "max_temp_c": weather_data["max_temp_c"],
        "min_temp_c": weather_data["min_temp_c"],
        "rain_5d_mm": weather_data["rain_5d_mm"],
    }

    if st.button("🚀 የAI ውሳኔ እና ምክር አግኝ (Get AI Recommendation)", type="primary"):
        percept = FieldPercept(
            soil_moisture=est_moisture,
            temp_c=weather_data["temp_c"],
            humidity_pct=weather_data["humidity_pct"],
            wind_ms=weather_data["wind_ms"],
            rain_forecast_mm=weather_data["rain_forecast_mm"],
            rain_prob_pct=weather_data["rain_prob_pct"],
            rain_5d_mm=weather_data["rain_5d_mm"],
            min_temp_c=weather_data["min_temp_c"],
            max_temp_c=weather_data["max_temp_c"],
            crop=crop,
            stage=stage,
            soil_key=soil_key,
            farming_mode="Irrigated" if is_irrigated else "Rainfed",
            elevation=weather_data["elevation"],
            hour_et=time_season["hour_24"],
            month_num=time_season["month"],
        )
        best_action, df_eval, xai = ai_agent.decide(percept)

        st.markdown("---")
        st.subheader("✅ የAI ውሳኔ እና ምክር (AI Decision & Advisory)")

        if is_irrigated:
            liters = df_eval.iloc[0]["Water (L/m²)"]
            d1, d2, d3 = st.columns(3)
            d1.metric("💧 ውሳኔ / Action", best_action.split(" (")[0])
            d2.metric("🚿 የውሃ መጠን / Water", f"{liters} L/m²")
            d3.metric("🌡️ የ24 ሰዓት ትነት / ET Loss", f"{xai['et_drop']} %")
        else:
            st.success(f"🌦️ **የዝናብ እርሻ ውሳኔ:** {best_action}")

        if lang_mode == "Bilingual (አማርኛ + English)":
            st.info(f"**🇪🇹 አማርኛ ማብራሪያ:** {xai['am']}

**🇬🇧 English Explanation:** {xai['en']}")
        elif lang_mode == "አማርኛ ብቻ (Amharic)":
            st.info(f"**🇪🇹 አማርኛ ማብራሪያ:** {xai['am']}")
        else:
            st.info(f"**🇬🇧 English Explanation:** {xai['en']}")

        a1, a2, a3 = st.columns(3)
        with a1:
            st.markdown(f"<div class='card-box'><b>🌾 ተስማሚ ሰብሎች:</b><br>{crop_rec_text}</div>", unsafe_allow_html=True)
        with a2:
            st.markdown(f"<div class='card-box'><b>⚠️ የአየርና ወቅት ማስጠንቀቂያ:</b><br>{xai['hazards_am']}</div>", unsafe_allow_html=True)
        with a3:
            st.markdown(f"<div class='card-box'><b>🧪 የማዳበሪያ ምክር:</b><br>{xai['fert_am']}</div>", unsafe_allow_html=True)

        log_advisory(
            st.session_state.current_user["name"],
            f"{active_plot['plot_label']} ({weather_data['elevation']:.0f}m)",
            "Irrigated" if is_irrigated else "Rainfed",
            soil_label,
            f"{est_moisture:.0f}%",
            crop_rec_text,
            xai["hazards_am"],
            xai["fert_am"],
            best_action,
        )

# ==============================================================================
# TAB 2: AI CROP DISEASE DOCTOR (Photo Diagnosis)
# ==============================================================================
with tab_doctor:
    st.subheader("🌿 የሰብል በሽታ መመርመሪያ በፎቶ (AI Plant Disease Doctor)")
    st.caption("የታመመውን ሰብል ቅጠል ወይም ግንድ በቅርበት ፎቶ በማንሳት በሽታውንና መፍትሔውን ይወቁ።")

    doc_crop = st.selectbox(
        "የተጠቃው ሰብል ዓይነት / Affected Crop",
        [
            "Potato (ድንች)",
            "Tomato (ቲማቲም)",
            "Onion (ቀይ ሽንኩርት)",
            "Wheat / Barley / Teff (ስንዴ / ገብስ / ጤፍ)",
            "Maize (በቆሎ)",
            "Chickpea / Lentil (ሽምብራ / ምስር)",
        ],
        key="doc_crop_select",
    )

    d_cam, d_up = st.tabs(["📸 የቅጠሉን ፎቶ አንሳ (Camera)", "🖼️ ከጋለሪ ምረጥ (Upload Leaf Photo)"])
    leaf_file = None
    with d_cam:
        lc = st.camera_input("የታመመውን ቅጠል በቅርበት ያንሱ", key="leaf_cam")
        if lc:
            leaf_file = lc
    with d_up:
        lu = st.file_uploader("የቅጠል ፎቶ ይምረጡ", type=["jpg", "jpeg", "png"], key="leaf_up")
        if lu:
            leaf_file = lu

    if leaf_file is not None:
        leaf_img = Image.open(leaf_file)
        st.image(leaf_img, caption="የተነሳው የሰብል ፎቶ / Captured Crop Leaf", width=260)

        with st.spinner("🔍 AI ቅጠሉን እና የአካባቢውን የአየር ሁኔታ እየመረመረ ነው..."):
            diag = diagnose_plant_disease(
                leaf_img,
                doc_crop,
                weather_data,
                time_season["season_am"],
            )

        if not diag["is_plant"]:
            st.error(diag["message_am"])
        else:
            st.warning(f"🩺 **የተገኘው ምልክት / Diagnosis:** {diag['disease_am']} ({diag['disease_en']})")
            st.info(f"**📋 ዝርዝር ማብራሪያ:** {diag['explanation_am']}")
            st.success(f"**💊 የመከላከያና የመፍትሔ እርምጃ (Treatment):**

{diag['treatment_am']}")
            st.caption("⚠️ ማሳሰቢያ፦ የኬሚካል መድኃኒት መርጨት ካስፈለገ ትክክለኛውን መጠን ከአካባቢዎ የግብርና ባለሙያ (DA) ጋር ያማክሩ።")

# ==============================================================================
# TAB 3: CONTEXT-AWARE AMHARIC AGRONOMIST CHATBOT
# ==============================================================================
with tab_chat:
    st.subheader("💬 የግብርና ባለሙያ ውይይት (AI Agronomist Chat)")
    st.caption("ስለ መስኖ፣ አፈር፣ ማዳበሪያ፣ ውርጭ ወይም ሰብል በሽታ ማንኛውንም ጥያቄ በአማርኛ ወይም በእንግሊዝኛ ይጠይቁ።")

    # Quick One-Tap Questions for Farmers
    st.markdown("**⚡ ፈጣን ጥያቄዎች (በአንድ ንክኪ ይጠይቁ):**")
    qb1, qb2, qb3 = st.columns(3)
    quick_q = None
    if qb1.button("🌿 ቅጠሉ ቢጫ ሆነብኝ ምን ላድርግ?"):
        quick_q = "የሰብሌ ቅጠል ቢጫ ሆነብኝ ምን ላድርግ?"
    if qb2.button("❄️ ውርጭ እንዴት ልከላከል?"):
        quick_q = "በማሳዬ ላይ ውርጭ እንዳይመታብኝ ምን ላድርግ?"
    if qb3.button("🧪 ማዳበሪያ መቼ ልጨምር?"):
        quick_q = "ለዚህ ማሳዬ ማዳበሪያ (UREA/NPS) መቼ እና እንዴት ልጨምር?"

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input("ጥያቄዎን እዚህ ይጻፉ (ወይም በስልክዎ ማይክሮፎን ይናገሩ)...")
    final_q = quick_q if quick_q else user_q

    if final_q:
        st.session_state.chat_history.append({"role": "user", "content": final_q})
        with st.chat_message("user"):
            st.markdown(final_q)

        ctx = st.session_state.get("last_context", {
            "plot": active_plot["plot_label"],
            "elevation": weather_data["elevation"],
            "climate_zone": weather_data["climate_zone_am"],
            "season": time_season["season_am"],
            "time_period": time_season["period"],
            "soil": "ጥቁር / ዋልካ አፈር",
            "moisture": 30.0,
            "crop": "Onion (Fogera Dry-Season)",
            "temp_c": weather_data["temp_c"],
            "max_temp_c": weather_data["max_temp_c"],
            "min_temp_c": weather_data["min_temp_c"],
            "rain_5d_mm": weather_data["rain_5d_mm"],
        })

        ans = ask_agronomist_chat(final_q, ctx)
        st.session_state.chat_history.append({"role": "assistant", "content": ans})
        with st.chat_message("assistant"):
            st.markdown(ans)

# ==============================================================================
# TAB 4: 7-DAY SIMULATION DASHBOARD
# ==============================================================================
with tab_dashboard:
    st.subheader("📊 7-Day Closed-Loop Utility Simulation")
    sim_col1, sim_col2, sim_col3 = st.columns(3)
    with sim_col1:
        sim_crop = st.selectbox("Simulation Crop", list(CROP_PROFILES.keys()), key="sim_crop")
    with sim_col2:
        sim_soil = st.selectbox("Simulation Soil", ["black", "red", "brown"], key="sim_soil")
    with sim_col3:
        init_m = st.slider("Initial Soil Moisture (%)", 15, 50, 30, key="sim_init_m")

    days = [f"Day {i}" for i in range(1, 8)]
    rain_forecast = [0.0, 0.0, 12.0, 0.0, 0.0, 9.0, 0.0]
    temps = [23.0, 24.5, 19.0, 22.0, 24.0, 20.0, 23.5]

    m_ai, m_rule = float(init_m), float(init_m)
    w_ai_list, w_rule_list = [], []
    m_ai_hist, m_rule_hist = [], []

    for d_idx in range(7):
        p_sim = FieldPercept(
            soil_moisture=m_ai,
            temp_c=temps[d_idx],
            humidity_pct=58.0,
            wind_ms=2.2,
            rain_forecast_mm=rain_forecast[d_idx],
            rain_prob_pct=70.0 if rain_forecast[d_idx] > 0 else 15.0,
            rain_5d_mm=sum(rain_forecast),
            min_temp_c=8.0,
            max_temp_c=temps[d_idx] + 3.0,
            crop=sim_crop,
            stage="Mid-Season",
            soil_key=sim_soil,
            farming_mode="Irrigated",
            elevation=weather_data["elevation"],
            hour_et=8,
            month_num=time_season["month"],
        )
        _, df_sim, xai_sim = ai_agent.decide(p_sim)
        w_ai = float(df_sim.iloc[0]["Water (L/m²)"])
        w_rule = 12.0 if m_rule < 35.0 else 0.0

        et_loss = xai_sim["et_drop"]
        m_ai = max(10.0, min(65.0, m_ai + (w_ai * 0.65) + (rain_forecast[d_idx] * 0.75) - et_loss))
        m_rule = max(10.0, min(65.0, m_rule + (w_rule * 0.65) + (rain_forecast[d_idx] * 0.75) - et_loss))

        w_ai_list.append(w_ai)
        w_rule_list.append(w_rule)
        m_ai_hist.append(round(m_ai, 1))
        m_rule_hist.append(round(m_rule, 1))

    tot_ai = sum(w_ai_list) * 100
    tot_rule = sum(w_rule_list) * 100
    saved_pct = ((tot_rule - tot_ai) / tot_rule * 100) if tot_rule > 0 else 0.0

    k1, k2, k3 = st.columns(3)
    k1.metric("🤖 AI Agent Water (100m²)", f"{tot_ai:.0f} L")
    k2.metric("📏 Static Rule Water", f"{tot_rule:.0f} L")
    k3.metric("💧 Water Saved", f"{saved_pct:.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        st.line_chart(pd.DataFrame({"Day": days, "AI Agent (%)": m_ai_hist, "Static Rule (%)": m_rule_hist}).set_index("Day"))
    with c2:
        st.bar_chart(pd.DataFrame({"Day": days, "AI Agent": w_ai_list, "Static Rule": w_rule_list}).set_index("Day"))

# ==============================================================================
# TAB 5: ACCOUNT, PLOTS & ADMIN
# ==============================================================================
with tab_account:
    acc_col1, acc_col2 = st.columns(2)
    with acc_col1:
        st.subheader("👨‍🌾 Farmer Registration / Login")
        st.caption(f"አሁን የገቡት በ፦ **{st.session_state.current_user['name']}**")
        auth_mode = st.radio("ምርጫ / Mode", ["Login (መግቢያ)", "Sign Up (አዲስ ምዝገባ)"], horizontal=True)

        if auth_mode.startswith("Sign Up"):
            new_name = st.text_input("ሙሉ ስም / Full Name")
            new_phone = st.text_input("ስልክ ቁጥር / Phone Number")
            new_pin = st.text_input("ባለ 4-አሃዝ PIN", type="password", max_chars=4)
            new_ftype = st.selectbox("የእርሻ ዓይነት", ["Irrigated", "Rainfed"])
            if st.button("መዝግብ / Register"):
                if new_name and new_phone and len(new_pin) == 4:
                    conn = sqlite3.connect(DB_PATH)
                    c = conn.cursor()
                    try:
                        c.execute(
                            "INSERT INTO farmers VALUES (?, ?, ?, ?, ?)",
                            (new_phone, new_name, new_pin, new_ftype, datetime.now().strftime("%Y-%m-%d")),
                        )
                        conn.commit()
                        st.session_state.current_user = {"name": new_name, "phone": new_phone}
                        st.success(f"እንኳን ደህና መጡ {new_name}! ምዝገባው ተሳክቷል።")
                    except sqlite3.IntegrityError:
                        st.error("ይህ ስልክ ቁጥር ቀድሞ ተመዝግቧል።")
                    finally:
                        conn.close()
                else:
                    st.warning("እባክዎ ሁሉንም መረጃ በትክክል ያስገቡ።")
        else:
            log_phone = st.text_input("ስልክ ቁጥር / Phone")
            log_pin = st.text_input("PIN", type="password", max_chars=4)
            if st.button("ግባ / Login"):
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute("SELECT name, phone FROM farmers WHERE phone=? AND pin=?", (log_phone, log_pin))
                row = c.fetchone()
                conn.close()
                if row:
                    st.session_state.current_user = {"name": row[0], "phone": row[1]}
                    st.success(f"እንኳን ደህና መጡ {row[0]}!")
                else:
                    st.error("የተሳሳተ ስልክ ቁጥር ወይም PIN።")

    with acc_col2:
        st.subheader("🛡️ Agronomist / Admin Dashboard")
        admin_pass = st.text_input("Admin Password (ነባሪ: admin123)", type="password")
        if admin_pass == "admin123":
            conn = sqlite3.connect(DB_PATH)
            df_logs = pd.read_sql_query("SELECT * FROM advisory_logs ORDER BY id DESC LIMIT 50", conn)
            df_plots = pd.read_sql_query("SELECT * FROM farmer_plots", conn)
            conn.close()
            st.markdown("**Registered Farmer Plots (የተመዘገቡ ማሳዎች)**")
            st.dataframe(df_plots, use_container_width=True)
            st.markdown("**Recent AI Advisory Logs**")
            st.dataframe(df_logs, use_container_width=True)
        elif admin_pass:
            st.error("የተሳሳተ የAdmin ይለፍ ቃል።")
