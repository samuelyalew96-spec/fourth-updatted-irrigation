import sqlite3
import math
from datetime import datetime
import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image

from smart_features import (
    CROP_PROFILES,
    SOIL_RETENTION,
    FieldPercept,
    analyze_soil_photo,
    is_soil_image,
    diagnose_plant_disease,
    get_ethiopian_time_and_season,
    fetch_microclimate_weather,
    HybridSmartIrrigationAgent,
    ask_agronomist_chat,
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
        max-width: 1150px;
    }
    .stButton > button {
        width: 100%;
        border-radius: 12px;
        min-height: 46px;
        font-weight: 600;
        font-size: 15px;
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
        font-size: 1.35rem;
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
        CREATE TABLE IF NOT EXISTS farm_plots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_phone TEXT NOT NULL,
            plot_name TEXT NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            elevation REAL NOT NULL,
            climate_zone TEXT NOT NULL,
            soil_type TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS advisory_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_label TEXT,
            plot_label TEXT,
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


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def auto_match_or_register_plot(farmer_phone, lat, lon, elevation, climate_zone, soil_label=""):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT id, plot_name, lat, lon, elevation, climate_zone, soil_type FROM farm_plots WHERE farmer_phone=?",
        (farmer_phone,),
    )
    plots = c.fetchall()

    for p in plots:
        dist = haversine_m(lat, lon, p[2], p[3])
        if dist <= 250.0:
            if soil_label and not p[6]:
                c.execute("UPDATE farm_plots SET soil_type=? WHERE id=?", (soil_label, p[0]))
                conn.commit()
            conn.close()
            return {
                "id": p[0],
                "plot_name": p[1],
                "lat": p[2],
                "lon": p[3],
                "elevation": p[4],
                "climate_zone": p[5],
                "soil_type": soil_label or p[6],
                "is_new": False,
            }

    plot_num = len(plots) + 1
    new_name = f"ማሳ #{plot_num} ({climate_zone})"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    c.execute(
        "INSERT INTO farm_plots (farmer_phone, plot_name, lat, lon, elevation, climate_zone, soil_type, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (farmer_phone, new_name, lat, lon, elevation, climate_zone, soil_label, now_str),
    )
    new_id = c.lastrowid
    conn.commit()
    conn.close()
    return {
        "id": new_id,
        "plot_name": new_name,
        "lat": lat,
        "lon": lon,
        "elevation": elevation,
        "climate_zone": climate_zone,
        "soil_type": soil_label,
        "is_new": True,
    }


def get_farmer_plots(farmer_phone):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT id, plot_name, lat, lon, elevation, climate_zone, soil_type FROM farm_plots WHERE farmer_phone=? ORDER BY id ASC",
        (farmer_phone,),
    )
    rows = c.fetchall()
    conn.close()
    return rows


def log_advisory(
    farmer_label,
    plot_label,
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
            farmer_label, plot_label, farming_type, soil_type, moisture_status,
            crop_advice, hazard_alert, fertilizer_advice, action_decision, timestamp
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            farmer_label,
            plot_label,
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
def load_agent():
    return HybridSmartIrrigationAgent()


ai_agent = load_agent()

if "current_user" not in st.session_state:
    st.session_state.current_user = {"name": "Guest Farmer / እንግዳ ገበሬ", "phone": "Guest"}

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Silent Browser GPS Query Param Bridge
q_params = st.query_params
detected_lat = None
detected_lon = None
try:
    if "lat" in q_params and "lon" in q_params:
        detected_lat = float(q_params["lat"])
        detected_lon = float(q_params["lon"])
except Exception:
    detected_lat, detected_lon = None, None

# Inject lightweight silent GPS auto-detector JS if lat/lon not yet in URL
if detected_lat is None or detected_lon is None:
    st.components.v1.html(
        """
        <script>
        if (navigator.geolocation) {
            navigator.geolocation.getCurrentPosition(
                function(pos) {
                    const url = new URL(window.parent.location.href);
                    if (!url.searchParams.has('lat')) {
                        url.searchParams.set('lat', pos.coords.latitude.toFixed(5));
                        url.searchParams.set('lon', pos.coords.longitude.toFixed(5));
                        window.parent.history.replaceState({}, '', url);
                    }
                },
                function(err) {},
                {timeout: 4000}
            );
        }
        </script>
        """,
        height=0,
    )

# Ethiopian Time & Season Context
time_ctx = get_ethiopian_time_and_season()

# Top Banner & Language Selector
top_col1, top_col2 = st.columns([3, 1])
with top_col1:
    st.markdown(
        """
        <div class="app-banner">
            <h2>🌱 Debre Tabor & Fogera Smart Irrigation AI</h2>
            <p>የደብረ ታቦር እና ፎገራ ብልህ የመስኖ፣ የሰብል ሐኪም እና የግብርና አማካሪ</p>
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

# Autonomous Multi-Plot & Elevation Micro-Climate Resolution
farmer_phone = st.session_state.current_user["phone"]
saved_plots = get_farmer_plots(farmer_phone)

active_lat = detected_lat if detected_lat is not None else 11.8500
active_lon = detected_lon if detected_lon is not None else 38.0100
active_plot_label = "ነባሪ ማሳ (Debre Tabor Default)"

if detected_lat is not None and detected_lon is not None:
    prelim_weather = fetch_microclimate_weather(detected_lat, detected_lon)
    matched_plot = auto_match_or_register_plot(
        farmer_phone,
        detected_lat,
        detected_lon,
        prelim_weather["elevation"],
        prelim_weather["climate_zone"],
    )
    active_plot_label = matched_plot["plot_name"]
    saved_plots = get_farmer_plots(farmer_phone)
elif saved_plots:
    first_p = saved_plots[0]
    active_lat, active_lon = first_p[2], first_p[3]
    active_plot_label = first_p[1]

# Allow switching between registered plots if farmer is at home with multiple plots
if len(saved_plots) > 1:
    plot_options = {p[1]: p for p in saved_plots}
    default_idx = list(plot_options.keys()).index(active_plot_label) if active_plot_label in plot_options else 0
    selected_p_name = st.selectbox(
        "📍 የገበሬው ማሳዎች (Agent-Detected Farm Plots)",
        list(plot_options.keys()),
        index=default_idx,
    )
    chosen_p = plot_options[selected_p_name]
    active_lat, active_lon = chosen_p[2], chosen_p[3]
    active_plot_label = chosen_p[1]

weather_data = fetch_microclimate_weather(active_lat, active_lon)

# Context Strip: Plot Elevation, Climate Zone, Ethiopian Time & Season
st.caption(
    f"📍 **ማሳ:** {active_plot_label} | 🏔️ **ከፍታ:** {weather_data['elevation']:.0f}m ({weather_data['climate_zone']}) | "
    f"🕒 **ሰዓት:** {time_ctx['eth_time_label']} ({time_ctx['period_am']}) | 🗓️ **ወቅት:** {time_ctx['season_am']}"
)

# 5 Main Tabs
tab_mobile, tab_disease, tab_chat, tab_dashboard, tab_account = st.tabs([
    "💧 መስኖ እና አፈር",
    "🌿 የሰብል በሽታ መመርመሪያ",
    "💬 ባለሙያ ጠይቅ (AI Chat)",
    "📊 ዳሽቦርድ",
    "👤 መለያና ባለሙያ",
])

# ==============================================================================
# TAB 1: IRRIGATION & SOIL (Autonomous Micro-Climate + Non-Soil Filter)
# ==============================================================================
with tab_mobile:
    w1, w2, w3, w4 = st.columns(4)
    w1.metric("🌡️ የአሁኑ ሙቀት", f"{weather_data['temp_c']} °C", f"ከፍተኛ {weather_data['max_temp_c']}°C")
    w2.metric("🌧️ የዛሬ ዝናብ", f"{weather_data['rain_forecast_mm']} mm", f"ዕድል {weather_data['rain_prob_pct']:.0f}%")
    w3.metric("🌦️ የ5 ቀን ዝናብ", f"{weather_data['rain_5d_mm']} mm")
    w4.metric("🏔️ ከፍታ (Elevation)", f"{weather_data['elevation']:.0f} m")

    if time_ctx["time_advice_am"]:
        st.info(f"🕒 **የሰዓት እና ወቅት ግንዛቤ፦** {time_ctx['time_advice_am']}")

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

    farming_mode_clean = "Irrigated" if farming_type.startswith("Irrigated") else "Rainfed"

    st.markdown("### 2️⃣ የአፈር ፎቶ ያንሱ ወይም ይምረጡ (Soil Photo / Manual)")
    input_method = st.radio(
        "መረጃ መስጫ መንገድ / Input Method",
        ["📷 ካሜራ / ፎቶ አንሳ (Camera/Upload)", "🎚️ ያለ ፎቶ በእጅ መሙላት (Manual Input)"],
        horizontal=True,
    )

    soil_key = "black"
    soil_label_display = SOIL_RETENTION["black"]["label_am"]
    est_moisture = 32.0
    crop_rec_text = "ጤፍ፣ ሽምብራ፣ ስንዴ፣ ምስር፣ ሩዝ"

    if input_method.startswith("📷"):
        cam_tab, up_tab = st.tabs(["📸 በስልክ ካሜራ አንሳ", "🖼️ ከጋለሪ ምረጥ"])
        img_file = None
        with cam_tab:
            c_img = st.camera_input("የአፈሩን ፎቶ በቅርበት ያንሱ", key="soil_cam")
            if c_img:
                img_file = c_img
        with up_tab:
            u_img = st.file_uploader("የአፈር ፎቶ ይምረጡ", type=["jpg", "jpeg", "png"], key="soil_up")
            if u_img:
                img_file = u_img

        if img_file is not None:
            pil_img = Image.open(img_file)
            st.image(pil_img, caption="የተነሳው ፎቶ / Captured Image", width=250)

            valid_soil, soil_conf = is_soil_image(pil_img)
            if not valid_soil:
                st.error(
                    "🚫 **የተሳሳተ ፎቶ (Not a Soil Image):** ያስገቡት ፎቶ አፈር አይመስልም (ቅጠል፣ ሰማይ፣ እንስሳ ወይም ሌላ ነገር ሊሆን ይችላል)። "
                    "እባክዎ የእርሻውን አፈር ብቻ በቅርበት አንስተው እንደገና ይሞክሩ።

"
                    "**Invalid Image:** Please upload a clear close-up photo of bare soil."
                )
                st.stop()

            vision_res = analyze_soil_photo(pil_img)
            soil_key = vision_res["soil_key"]
            soil_label_display = f"{vision_res['soil_am']} ({vision_res['soil_en']})"
            est_moisture = vision_res["est_moisture"]
            crop_rec_text = f"{vision_res['crops_am']} ({vision_res['crops_en']})"

            if detected_lat is not None and detected_lon is not None:
                auto_match_or_register_plot(
                    farmer_phone,
                    detected_lat,
                    detected_lon,
                    weather_data["elevation"],
                    weather_data["climate_zone"],
                    vision_res["soil_am"],
                )

            st.success(f"🔍 **የተለየ አፈር:** {vision_res['soil_am']} | **የእርጥበት ግምት:** {est_moisture:.0f}%")

            if vision_res["uncertain"]:
                st.warning("🤔 **ተጨማሪ ማረጋገጫ:** የፎቶው ብርሃን መካከለኛ ስለሆነ አፈሩን በእጅዎ ሲነኩት ምን ይመስላል?")
                feel = st.radio(
                    "የአፈር ሁኔታ / Soil Feel",
                    [
                        "Dry & Crumbly (ደረቅና የሚፈረፈር)",
                        "Slightly Moist (መካከለኛ እርጥብ)",
                        "Wet & Sticky (በጣም እርጥብና የሚያጣብቅ)",
                    ],
                    horizontal=True,
                )
                if feel.startswith("Dry"):
                    est_moisture = 22.0
                elif feel.startswith("Slightly"):
                    est_moisture = 35.0
                else:
                    est_moisture = 52.0
    else:
        q1, q2 = st.columns(2)
        with q1:
            soil_choice = st.selectbox(
                "የአፈር ዓይነት / Soil Type",
                ["black - ጥቁር ዋልካ (Black Vertisol)", "red - ቀይ አፈር (Red Nitisol)", "brown - ቡናማ አፈር (Brown Loam)"],
            )
            soil_key = soil_choice.split(" - ")[0]
            soil_label_display = SOIL_RETENTION[soil_key]["label_am"]
        with q2:
            est_moisture = st.slider("የአፈር እርጥበት መጠን (%) / Soil Moisture %", 10, 65, 30)

    # Save active context for AI Chat & Disease Doctor
    st.session_state["active_farm_context"] = {
        "plot": active_plot_label,
        "elevation": weather_data["elevation"],
        "climate_zone": weather_data["climate_zone"],
        "soil": soil_label_display,
        "crop": crop,
        "moisture": est_moisture,
        "temp_c": weather_data["temp_c"],
        "rain_5d": weather_data["rain_5d_mm"],
        "season": time_ctx["season_am"],
        "time_period": time_ctx["period_am"],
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
            farming_mode=farming_mode_clean,
            elevation=weather_data["elevation"],
            climate_zone=weather_data["climate_zone"],
            season_am=time_ctx["season_am"],
            period_am=time_ctx["period_am"],
        )
        best_action, df_eval, xai = ai_agent.decide(percept)

        st.markdown("---")
        st.subheader("✅ የAI ውሳኔ እና ምክር (AI Decision & Advisory)")

        if farming_mode_clean == "Irrigated":
            liters = df_eval.iloc[0]["Water (L/m²)"]
            pump_min = int(round(liters * 1.6))
            d1, d2, d3 = st.columns(3)
            d1.metric("💧 ውሳኔ / Action", best_action.split(" (")[0])
            d2.metric("🚿 የውሃ መጠን", f"{liters:.0f} L/m²")
            d3.metric("⏱️ የፓምፕ ሰዓት", f"{pump_min} ደቂቃ")
        else:
            st.success(f"🌾 **የዝናብ እርሻ ውሳኔ:** {best_action}")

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
            st.markdown(f"<div class='card-box'><b>⚠️ የአየር ሁኔታ ማስጠንቀቂያ:</b><br>{xai['hazards_am']}</div>", unsafe_allow_html=True)
        with a3:
            st.markdown(f"<div class='card-box'><b>🧪 የማዳበሪያ ምክር:</b><br>{xai['fert_am']}</div>", unsafe_allow_html=True)

        log_advisory(
            st.session_state.current_user["name"],
            active_plot_label,
            farming_mode_clean,
            soil_label_display,
            f"{est_moisture:.0f}%",
            crop_rec_text,
            xai["hazards_am"],
            xai["fert_am"],
            best_action,
        )

# ==============================================================================
# TAB 2: AI CROP DISEASE DOCTOR (Photo Diagnosis)
# ==============================================================================
with tab_disease:
    st.subheader("🌿 የሰብል በሽታ መመርመሪያ (AI Crop Disease Doctor)")
    st.caption("የታመመውን ሰብል ቅጠል ወይም ግንድ በቅርበት ፎቶ በማንሳት በሽታውንና መፍትሔውን ይወቁ።")

    d_col1, d_col2 = st.columns(2)
    with d_col1:
        dis_crop = st.selectbox("የተክሉ ዓይነት / Select Crop", list(CROP_PROFILES.keys()), key="dis_crop")
    with d_col2:
        dis_input = st.radio("የፎቶ መንገድ", ["📸 በካሜራ አንሳ", "🖼️ ከጋለሪ ምረጥ"], horizontal=True, key="dis_in")

    dis_file = None
    if dis_input.startswith("📸"):
        dis_file = st.camera_input("የታመመውን ቅጠል ፎቶ ያንሱ", key="dis_cam")
    else:
        dis_file = st.file_uploader("የቅጠል ፎቶ ይምረጡ", type=["jpg", "jpeg", "png"], key="dis_up")

    if dis_file is not None:
        leaf_img = Image.open(dis_file)
        st.image(leaf_img, caption="የተመረመረ የቅጠል ፎቶ / Leaf Sample", width=260)

        diag = diagnose_plant_disease(
            leaf_img,
            dis_crop,
            weather_data["temp_c"],
            weather_data["humidity_pct"],
            weather_data["climate_zone"],
        )

        if not diag["is_plant"]:
            st.error(
                "🚫 **የተሳሳተ ፎቶ:** ያስገቡት ፎቶ የተክል ቅጠል አይመስልም። እባክዎ የታመመውን ሰብል ቅጠል በቅርበት አንስተው ይሞክሩ።"
            )
        else:
            st.warning(f"🔬 **የተገኘው ምልክት / Diagnosis:** {diag['disease_am']} ({diag['disease_en']})")
            st.info(f"💊 **የመፍትሔ እርምጃ (Treatment):**

{diag['treatment_am']}")
            st.caption(f"🇬🇧 **English Summary:** {diag['treatment_en']}")

# ==============================================================================
# TAB 3: CONTEXT-AWARE AMHARIC AGRONOMIST AI CHAT
# ==============================================================================
with tab_chat:
    st.subheader("💬 የግብርና ባለሙያ ውይይት (AI Agronomist Chat)")
    st.caption("ስለ ሰብልዎ፣ አፈርዎ፣ ውርጭ፣ ማዳበሪያ ወይም መስኖ በአማርኛ ይጠይቁ፤ Agent-ኡ የማሳዎን ሁኔታ አገናዝቦ ይመልሳል።")

    farm_ctx = st.session_state.get(
        "active_farm_context",
        {
            "plot": active_plot_label,
            "elevation": weather_data["elevation"],
            "climate_zone": weather_data["climate_zone"],
            "soil": "ጥቁር ዋልካ አፈር",
            "crop": "Onion (Fogera Dry-Season)",
            "moisture": 32.0,
            "temp_c": weather_data["temp_c"],
            "rain_5d": weather_data["rain_5d_mm"],
            "season": time_ctx["season_am"],
            "time_period": time_ctx["period_am"],
        },
    )

    st.markdown("**ፈጣን የጥያቄ ቁልፎች (Quick Questions):**")
    qb1, qb2, qb3 = st.columns(3)
    quick_q = None
    if qb1.button("🌿 ቅጠሉ ቢጫ ሆነብኝ ምን ላድርግ?"):
        quick_q = "የሰብሌ ቅጠል ቢጫ ሆነብኝ ምን ላድርግ?"
    if qb2.button("❄️ ውርጭ እንዴት ልከላከል?"):
        quick_q = "በማሳዬ ላይ ውርጭ እንዴት ልከላከል?"
    if qb3.button("🧪 ማዳበሪያ መቼ ልጨምር?"):
        quick_q = "ማዳበሪያ መቼ እና እንዴት ልጨምር?"

    user_q = st.chat_input("ጥያቄዎን በአማርኛ እዚህ ይጻፉ... (ለምሳሌ፦ ሽንኩርቴ ውሃ መቼ ይጠጣ?)")
    final_q = quick_q if quick_q else user_q

    if final_q:
        st.session_state.chat_history.append({"role": "user", "text": final_q})
        reply = ask_agronomist_chat(final_q, farm_ctx)
        st.session_state.chat_history.append({"role": "assistant", "text": reply})

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["text"])

# ==============================================================================
# TAB 4: 7-DAY SIMULATION DASHBOARD
# ==============================================================================
with tab_dashboard:
    st.subheader("📊 የ7 ቀን የመስኖ ንጽጽር (AI Agent vs. Static Rule vs. Fixed Timer)")
    sim_col1, sim_col2 = st.columns(2)
    with sim_col1:
        sim_crop = st.selectbox("Simulation Crop", list(CROP_PROFILES.keys()), key="sim_crop")
    with sim_col2:
        sim_soil = st.selectbox("Simulation Soil", ["black", "red", "brown"], key="sim_soil")

    days = [f"Day {i}" for i in range(1, 8)]
    rain_fc = [0.0, 0.0, 14.0, 0.0, 0.0, 8.0, 0.0]
    m_ai, m_rule, m_timer = 30.0, 30.0, 30.0
    w_ai_l, w_rule_l, w_timer_l = [], [], []
    m_ai_h, m_rule_h, m_timer_h = [], [], []

    for d_idx in range(7):
        p_sim = FieldPercept(
            soil_moisture=m_ai,
            temp_c=weather_data["temp_c"],
            humidity_pct=60.0,
            wind_ms=2.0,
            rain_forecast_mm=rain_fc[d_idx],
            rain_prob_pct=80.0 if rain_fc[d_idx] > 0 else 10.0,
            rain_5d_mm=sum(rain_fc),
            min_temp_c=weather_data["min_temp_c"],
            max_temp_c=weather_data["max_temp_c"],
            crop=sim_crop,
            stage="Mid-Season",
            soil_key=sim_soil,
            farming_mode="Irrigated",
            elevation=weather_data["elevation"],
            climate_zone=weather_data["climate_zone"],
            season_am=time_ctx["season_am"],
            period_am=time_ctx["period_am"],
        )
        _, df_s, xai_s = ai_agent.decide(p_sim)
        w_ai = float(df_s.iloc[0]["Water (L/m²)"])
        w_rule = 12.0 if m_rule < 35.0 else 0.0
        w_timer = 12.0 if d_idx % 2 == 0 else 0.0

        et_d = xai_s["et_drop"]
        m_ai = float(np.clip(m_ai + w_ai * 0.65 + rain_fc[d_idx] * 0.75 - et_d, 10.0, 70.0))
        m_rule = float(np.clip(m_rule + w_rule * 0.65 + rain_fc[d_idx] * 0.75 - et_d, 10.0, 70.0))
        m_timer = float(np.clip(m_timer + w_timer * 0.65 + rain_fc[d_idx] * 0.75 - et_d, 10.0, 70.0))

        w_ai_l.append(w_ai)
        w_rule_l.append(w_rule)
        w_timer_l.append(w_timer)
        m_ai_h.append(round(m_ai, 1))
        m_rule_h.append(round(m_rule, 1))
        m_timer_h.append(round(m_timer, 1))

    tot_ai, tot_rule, tot_timer = sum(w_ai_l) * 100, sum(w_rule_l) * 100, sum(w_timer_l) * 100
    saved_pct = ((tot_rule - tot_ai) / tot_rule * 100) if tot_rule > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🤖 AI Agent Water (100m²)", f"{tot_ai:.0f} L")
    k2.metric("📏 Static Rule Water", f"{tot_rule:.0f} L")
    k3.metric("⏱️ Fixed Timer Water", f"{tot_timer:.0f} L")
    k4.metric("💧 Water Saved", f"{saved_pct:.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        st.line_chart(pd.DataFrame({"Day": days, "AI Agent": m_ai_h, "Static Rule": m_rule_h, "Fixed Timer": m_timer_h}).set_index("Day"))
    with c2:
        st.bar_chart(pd.DataFrame({"Day": days, "AI Agent": w_ai_l, "Static Rule": w_rule_l, "Fixed Timer": w_timer_l}).set_index("Day"))

# ==============================================================================
# TAB 5: ACCOUNT, REGISTERED PLOTS & AGRONOMIST ADMIN
# ==============================================================================
with tab_account:
    acc1, acc2 = st.columns(2)
    with acc1:
        st.subheader("👨‍🌾 የገበሬ መለያ እና የተመዘገቡ ማሳዎች")
        st.caption(f"አሁን የገቡት በ፦ **{st.session_state.current_user['name']}**")
        auth_mode = st.radio("ምርጫ", ["Login (መግቢያ)", "Sign Up (አዲስ ምዝገባ)"], horizontal=True)

        if auth_mode.startswith("Sign Up"):
            n_name = st.text_input("ሙሉ ስም")
            n_phone = st.text_input("ስልክ ቁጥር")
            n_pin = st.text_input("ባለ 4-አሃዝ PIN", type="password", max_chars=4)
            n_ft = st.selectbox("የእርሻ ዓይነት", ["Irrigated", "Rainfed"])
            if st.button("መዝግብ"):
                if n_name and n_phone and len(n_pin) == 4:
                    conn = sqlite3.connect(DB_PATH)
                    c = conn.cursor()
                    try:
                        c.execute(
                            "INSERT INTO farmers VALUES (?, ?, ?, ?, ?)",
                            (n_phone, n_name, n_pin, n_ft, datetime.now().strftime("%Y-%m-%d")),
                        )
                        conn.commit()
                        st.session_state.current_user = {"name": n_name, "phone": n_phone}
                        st.success(f"እንኳን ደህና መጡ {n_name}!")
                    except sqlite3.IntegrityError:
                        st.error("ይህ ስልክ ቁጥር ቀድሞ ተመዝግቧል።")
                    finally:
                        conn.close()
        else:
            l_phone = st.text_input("ስልክ ቁጥር")
            l_pin = st.text_input("PIN", type="password", max_chars=4)
            if st.button("ግባ"):
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute("SELECT name, phone FROM farmers WHERE phone=? AND pin=?", (l_phone, l_pin))
                row = c.fetchone()
                conn.close()
                if row:
                    st.session_state.current_user = {"name": row[0], "phone": row[1]}
                    st.success(f"እንኳን ደህና መጡ {row[0]}!")
                else:
                    st.error("የተሳሳተ ስልክ ቁጥር ወይም PIN።")

        st.markdown("**📍 Agent-ኡ የለያቸው የእርስዎ ማሳዎች:**")
        my_plots = get_farmer_plots(st.session_state.current_user["phone"])
        if my_plots:
            st.dataframe(
                pd.DataFrame(my_plots, columns=["ID", "Plot Name", "Lat", "Lon", "Elevation (m)", "Zone", "Soil"]),
                use_container_width=True,
            )
        else:
            st.caption("ገና የተመዘገበ ማሳ የለም፤ በስልክዎ GPS ሲከፍቱ Agent-ኡ ራሱ ይመዘግባል።")

    with acc2:
        st.subheader("🛡️ የባለሙያ መቆጣጠሪያ (Admin Dashboard)")
        adm_pass = st.text_input("Admin Password (ነባሪ: admin123)", type="password")
        if adm_pass == "admin123":
            conn = sqlite3.connect(DB_PATH)
            df_l = pd.read_sql_query("SELECT * FROM advisory_logs ORDER BY id DESC LIMIT 50", conn)
            df_p = pd.read_sql_query("SELECT * FROM farm_plots", conn)
            conn.close()
            st.markdown("**የAI ውሳኔ ታሪክ (Advisory Logs)**")
            st.dataframe(df_l, use_container_width=True)
            st.markdown("**ሁሉም የተመዘገቡ ማሳዎች (All Farm Plots)**")
            st.dataframe(df_p, use_container_width=True)
