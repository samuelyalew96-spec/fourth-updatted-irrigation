import math
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import requests
from PIL import Image


def get_ethiopian_time_and_season():
    """
    የኢትዮጵያን ትክክለኛ ሰዓት (Africa/Addis_Ababa) እና የግብርና ወቅት (በጋ፣ በልግ፣ ክረምት) ይለያል።
    """
    now_et = datetime.now(ZoneInfo("Africa/Addis_Ababa"))
    hour = now_et.hour
    month = now_et.month

    # የቀኑ ሰዓት ግንዛቤ (Time-of-Day Context)
    if 5 <= hour < 10:
        time_period = "Morning"
        time_label_am = "ማለዳ (ለመስኖ በጣም ተስማሚ ሰዓት)"
        time_advice_am = "አሁን ማለዳ ስለሆነ ትነት አነስተኛ ነው፤ ውሃ ለማጠጣት በጣም ጥሩ ሰዓት ነው።"
        time_advice_en = "Morning hours have low evaporation—ideal time to irrigate."
    elif 10 <= hour < 16:
        time_period = "Midday"
        time_label_am = "ቀትር (ከፍተኛ የፀሐይ ትነት ሰዓት)"
        time_advice_am = "አሁን ቀትር ስለሆነ ውሃ ቢጠጣ በትነት ይባክናል፤ ከ10:00 ሰዓት (4:00 PM) በኋላ ያጠጡ።"
        time_advice_en = "Midday heat causes high evaporation loss; prefer irrigating after 4:00 PM."
    elif 16 <= hour < 20:
        time_period = "Evening"
        time_label_am = "አመሻሽ (ለመስኖና ውርጭ ጥንቃቄ ሰዓት)"
        time_advice_am = "አመሻሽ ላይ ማጠጣት ውሃው በሌሊት ወደ ሥር እንዲሰርግ ይረዳል።"
        time_advice_en = "Evening irrigation lets water soak deep overnight."
    else:
        time_period = "Night"
        time_label_am = "ሌሊት"
        time_advice_am = "ሌሊት ላይ ውርጭ ካለ ችግኞችን በጭድ መሸፈን ይመከራል።"
        time_advice_en = "Monitor for overnight frost in highland plots."

    # የኢትዮጵያ የግብርና ወቅቶች (Seasonal Intelligence)
    if month in [10, 11, 12, 1]:
        season_key = "Bega"
        season_am = "በጋ (የመስኖ እና የውርጭ ወቅት)"
        season_note_am = "በበጋ ወቅት በደጋማ አካባቢ ሌሊት ውርጭ ስለሚኖር ጥንቃቄ ያድርጉ፤ በፎገራ ሜዳ ደግሞ የመስኖ ትነትን ይከታተሉ።"
    elif month in [2, 3, 4, 5]:
        season_key = "Belg"
        season_am = "በልግ (የከፍተኛ ሙቀትና ትነት ወቅት)"
        season_note_am = "በበልግ ሙቀትና ደረቅ ንፋስ ስለሚበረታ ጉዝጓዝ (Mulch) በመጠቀም የአፈር እርጥበት ይጠብቁ።"
    else:
        season_key = "Kiremt"
        season_am = "ክረምት (የዝናብ እና የውሃ መተኛት ወቅት)"
        season_note_am = "በክረምት ዝናብ ሲበዛ በተለይ በዋልካ አፈር ላይ የውሃ ማፋሰሻ ቦይ ያውጡ፤ ማዳበሪያ ታጥቦ እንዳይሄድ ይጠንቀቁ።"

    return {
        "datetime_str": now_et.strftime("%Y-%m-%d %H:%M"),
        "hour": hour,
        "month": month,
        "time_period": time_period,
        "time_label_am": time_label_am,
        "time_advice_am": time_advice_am,
        "time_advice_en": time_advice_en,
        "season_key": season_key,
        "season_am": season_am,
        "season_note_am": season_note_am,
    }


def fetch_microclimate_weather(lat: float = 11.85, lon: float = 38.01):
    """
    የገበሬውን አንዷን ማሳ ትክክለኛ ከፍታ (Elevation)፣ የቀን ከፍተኛ ሙቀት (T_max) እና የቀጥታ የአየር ሁኔታ ያመጣል።
    የማለዳ ቅዝቃዜ ቆላማውን ቦታ ደጋ አድርጎ እንዳይመዘግብ ከፍታን እና T_maxን ይጠቀማል።
    """
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"
        "&daily=precipitation_sum,precipitation_probability_max,temperature_2m_min,temperature_2m_max"
        "&forecast_days=5&timezone=Africa%2FAddis_Ababa"
    )
    try:
        data = requests.get(url, timeout=6).json()
        elevation = float(data.get("elevation", 2650.0))
        curr = data["current"]
        daily = data["daily"]
        temp_c = float(curr["temperature_2m"])
        humidity_pct = float(curr["relative_humidity_2m"])
        wind_ms = round(float(curr["wind_speed_10m"]) / 3.6, 2)
        rain_now_mm = float(curr.get("precipitation", 0.0))
        rain_forecast_mm = float(daily["precipitation_sum"][0])
        rain_prob_pct = float(daily["precipitation_probability_max"][0])
        rain_5d_mm = round(float(sum(daily["precipitation_sum"])), 1)
        min_temp_c = float(min(daily["temperature_2m_min"]))
        max_temp_c = float(max(daily["temperature_2m_max"]))
        today_max_c = float(daily["temperature_2m_max"][0])
        source = "Open-Meteo Satellite Micro-Climate"
    except Exception:
        elevation = 1820.0 if lon < 37.85 else 2690.0
        temp_c = 19.5 if elevation >= 2400 else 24.5
        humidity_pct = 60.0
        wind_ms = 2.0
        rain_now_mm = 0.0
        rain_forecast_mm = 0.0
        rain_prob_pct = 15.0
        rain_5d_mm = 10.0
        min_temp_c = 6.0 if elevation >= 2400 else 12.0
        max_temp_c = 22.0 if elevation >= 2400 else 28.5
        today_max_c = max_temp_c
        source = "Offline Regional Estimate"

    # በከፍታ (Elevation) እና በቀኑ ከፍተኛ ሙቀት (T_max) የአየር ንብረት ቀጠናን መለየት
    if elevation >= 2500 or (elevation >= 2350 and today_max_c <= 22.5):
        zone_key = "Highland"
        zone_am = f"ቀዝቃዛ ደጋ (ከፍታ: {elevation:.0f}m)"
        zone_en = f"Cool Highland ({elevation:.0f}m)"
    elif elevation >= 2000:
        zone_key = "Midland"
        zone_am = f"ወይና ደጋ (ከፍታ: {elevation:.0f}m)"
        zone_en = f"Temperate Midland ({elevation:.0f}m)"
    else:
        zone_key = "Lowland"
        zone_am = f"ሞቃታማ ሜዳ / ቆላ (ከፍታ: {elevation:.0f}m)"
        zone_en = f"Warm Lowland / Plain ({elevation:.0f}m)"

    return {
        "source": source,
        "lat": round(lat, 5),
        "lon": round(lon, 5),
        "elevation": round(elevation, 1),
        "zone_key": zone_key,
        "zone_am": zone_am,
        "zone_en": zone_en,
        "temp_c": temp_c,
        "humidity_pct": humidity_pct,
        "wind_ms": wind_ms,
        "rain_now_mm": rain_now_mm,
        "rain_forecast_mm": rain_forecast_mm,
        "rain_prob_pct": rain_prob_pct,
        "rain_5d_mm": rain_5d_mm,
        "min_temp_c": min_temp_c,
        "max_temp_c": max_temp_c,
        "today_max_c": today_max_c,
    }


def haversine_meters(lat1, lon1, lat2, lon2):
    """ሁለት የGPS ነጥቦች ያላቸውን ርቀት በሜትር ያሰላል።"""
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def init_plots_table(db_path: str):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS farmer_plots (
            plot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_phone TEXT NOT NULL,
            plot_name TEXT NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            elevation REAL NOT NULL,
            zone_am TEXT NOT NULL,
            soil_type TEXT,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def auto_match_or_register_plot(db_path: str, farmer_phone: str, lat: float, lon: float, elevation: float, zone_am: str, soil_type: str = ""):
    """
    ገበሬው በአንድ ስልክ የተለያዩ ማሳዎች ቢኖሩትም (ለምሳሌ አንዱ ፎገራ ሌላው ደብረ ታቦር)
    በ200 ሜትር ርቀት ውስጥ ከሆነ የቀድሞውን ማሳ ይመርጣል፤ አዲስ ቦታ ከሆነ ደግሞ አዲስ ማሳ ራሱ ይመዘግባል።
    """
    init_plots_table(db_path)
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute(
        "SELECT plot_id, plot_name, lat, lon, elevation, zone_am, soil_type FROM farmer_plots WHERE farmer_phone=?",
        (farmer_phone,),
    )
    plots = c.fetchall()

    matched = None
    for p in plots:
        dist = haversine_meters(lat, lon, p[2], p[3])
        if dist <= 250.0:
            matched = {
                "plot_id": p[0],
                "plot_name": p[1],
                "lat": p[2],
                "lon": p[3],
                "elevation": p[4],
                "zone_am": p[5],
                "soil_type": soil_type or p[6],
                "is_new": False,
            }
            if soil_type:
                c.execute(
                    "UPDATE farmer_plots SET soil_type=?, updated_at=? WHERE plot_id=?",
                    (soil_type, datetime.now().strftime("%Y-%m-%d %H:%M"), p[0]),
                )
            break

    if matched is None:
        plot_num = len(plots) + 1
        plot_name = f"ማሳ #{plot_num} ({zone_am})"
        now_s = datetime.now().strftime("%Y-%m-%d %H:%M")
        c.execute(
            "INSERT INTO farmer_plots (farmer_phone, plot_name, lat, lon, elevation, zone_am, soil_type, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (farmer_phone, plot_name, lat, lon, elevation, zone_am, soil_type, now_s),
        )
        new_id = c.lastrowid
        matched = {
            "plot_id": new_id,
            "plot_name": plot_name,
            "lat": lat,
            "lon": lon,
            "elevation": elevation,
            "zone_am": zone_am,
            "soil_type": soil_type,
            "is_new": True,
        }

    conn.commit()
    conn.close()
    return matched


def get_farmer_plots(db_path: str, farmer_phone: str):
    init_plots_table(db_path)
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute(
        "SELECT plot_id, plot_name, lat, lon, elevation, zone_am, soil_type FROM farmer_plots WHERE farmer_phone=? ORDER BY plot_id ASC",
        (farmer_phone,),
    )
    rows = c.fetchall()
    conn.close()
    return [
        {
            "plot_id": r[0],
            "plot_name": r[1],
            "lat": r[2],
            "lon": r[3],
            "elevation": r[4],
            "zone_am": r[5],
            "soil_type": r[6] or "ያልተለየ",
        }
        for r in rows
    ]


def is_soil_image(pil_img: Image.Image):
    """
    የአፈር ያልሆኑ ፎቶዎችን (ቅጠል፣ ሰማይ፣ ሰው፣ ወረቀት) ለይቶ ያግዳል።
    """
    img_rgb = pil_img.convert("RGB").resize((160, 160))
    hsv_arr = np.array(img_rgb.convert("HSV"), dtype=np.float32)

    h = hsv_arr[:, :, 0] * (360.0 / 255.0)
    s = hsv_arr[:, :, 1] / 255.0
    v = hsv_arr[:, :, 2] / 255.0

    green_mask = (h >= 65) & (h <= 165) & (s > 0.22) & (v > 0.15)
    blue_mask = (h >= 170) & (h <= 260) & (s > 0.20)
    neon_mask = (s > 0.78) & (v > 0.45)
    white_mask = (s < 0.12) & (v > 0.85)

    non_soil_ratio = np.mean(green_mask | blue_mask | neon_mask | white_mask)

    earthy_hue = ((h <= 55) | (h >= 340)) & (s <= 0.78) & (v >= 0.08) & (v <= 0.88)
    dark_walka = (v < 0.35) & (s < 0.45)
    soil_ratio = np.mean(earthy_hue | dark_walka)

    if non_soil_ratio > 0.35 or soil_ratio < 0.50:
        return False, round(float(soil_ratio), 2)
    return True, round(float(soil_ratio), 2)


def diagnose_plant_disease(pil_img: Image.Image, crop_name: str, weather: dict):
    """
    የታመመውን ሰብል ቅጠል ፎቶ በቀለም ምልክቶች (ቢጫ መሆን፣ ቡናማ/ጥቁር ነጠብጣብ፣ ነጭ ሻጋታ)
    እና በአካባቢው የአየር ሁኔታ መሰረት በሽታውን ለይቶ መፍትሔ ይሰጣል።
    """
    img_rgb = pil_img.convert("RGB").resize((160, 160))
    hsv_arr = np.array(img_rgb.convert("HSV"), dtype=np.float32)

    h = hsv_arr[:, :, 0] * (360.0 / 255.0)
    s = hsv_arr[:, :, 1] / 255.0
    v = hsv_arr[:, :, 2] / 255.0

    healthy_green = np.mean((h >= 75) & (h <= 155) & (s > 0.25) & (v > 0.20))
    yellowing = np.mean((h >= 38) & (h < 75) & (s > 0.25) & (v > 0.30))
    brown_spots = np.mean((h >= 8) & (h < 38) & (s > 0.25) & (v >= 0.12) & (v <= 0.65))
    dark_necrosis = np.mean((v < 0.22) & (s < 0.50))
    powdery_white = np.mean((s < 0.18) & (v > 0.72))

    plant_presence = healthy_green + yellowing + brown_spots
    if plant_presence < 0.25:
        return {
            "valid_leaf": False,
            "disease_am": "የተክል ቅጠል አልተገኘም",
            "advice_am": "ያስገቡት ፎቶ የሰብል ቅጠል አይመስልም። እባክዎ የታመመውን ቅጠል በቅርበት አንስተው እንደገና ይሞክሩ።",
            "advice_en": "No clear plant leaf detected. Please capture a close-up photo of the affected leaf.",
        }

    crop_lower = crop_name.lower()

    if brown_spots > 0.16 or dark_necrosis > 0.18:
        if "potato" in crop_lower or "tomato" in crop_lower:
            disease_am = "የድንች / ቲማቲም ምች (Late / Early Blight)"
            advice_am = (
                "ቅጠሉ ላይ ቡናማ/ጥቁር የመቃጠል ምልክት ይታያል። የታመሙ ቅጠሎችን ወዲያውኑ ቆርጠው ያስወግዱ፤ "
                "ውሃ ከላይ በቅጠሉ ላይ አያፍስሱ (ሥሩ ላይ ብቻ ያጠጡ)፤ የፈንገስ መድኃኒት (Mancozeb/Ridomil) ከግብርና ባለሙያ ጋር አማክረው ይርጩ።"
            )
            advice_en = "Suspected Late/Early Blight. Remove infected leaves, avoid overhead watering, and consult an agronomist for fungicide."
        elif "onion" in crop_lower:
            disease_am = "የሽንኩርት ሐምራዊ ነጠብጣብ (Purple Blotch)"
            advice_am = (
                "የሽንኩርት ቅጠል ላይ ቡናማ/ሐምራዊ ነጠብጣብ ይታያል። በማሳው ላይ ውሃ እንዳይተኛ ቦይ ያውጡ፣ "
                "የታመሙ ቅጠሎችን ያስወግዱ እና ከግብርና ባለሙያ ጋር በመመካከር ተገቢውን ፀረ-ፈንገስ ይጠቀሙ።"
            )
            advice_en = "Suspected Onion Purple Blotch. Improve drainage, remove infected foliage, and consult a local DA."
        else:
            disease_am = "የፈንገስ ቅጠል ነጠብጣብ ወይም ዋግ (Fungal Leaf Spot / Rust)"
            advice_am = (
                "ቅጠሉ ላይ የፈንገስ ወይም የዋግ ምልክት ይታያል። አየር እንዲዘዋወር አረም ያጽዱ፣ ውሃ ማጠጣትን ይቀንሱ "
                "እና በሚቀጥለው ዘር ሰብል ያፈራርቁ።"
            )
            advice_en = "Fungal spot or rust symptoms detected. Control weeds, reduce excess moisture, and rotate crops."
    elif yellowing > 0.22:
        disease_am = "የቅጠል ቢጫ መሆን (የናይትሮጅን እጥረት / የውሃ መተኛት ወይም ቫይረስ)"
        advice_am = (
            "ቅጠሉ በብዛት ቢጫ ሆኗል። አፈሩ ውሃ የያዘ (ዋልካ) ከሆነ መጀመሪያ የውሃ ማፋሰሻ ቦይ ያውጡ፤ "
            "ውሃ ካልተኛ ደግሞ የናይትሮጅን (UREA) እጥረት ወይም በነጭ ዝንብ/ክሽክሽ የሚመጣ በሽታ ሊሆን ስለሚችል ቅጠሉ ሥር ተባይ መኖሩን ይፈትሹ።"
        )
        advice_en = "Severe leaf yellowing (chlorosis). Check for waterlogging first, then inspect for nitrogen deficiency or sap-sucking pests."
    elif powdery_white > 0.20:
        disease_am = "ነጭ ሻጋታ / አመዳይ (Powdery Mildew)"
        advice_am = (
            "ቅጠሉ ላይ ነጭ ዱቄት የሚመስል ሻጋታ ይታያል። የታመሙ ቅጠሎችን ያስወግዱ፣ በጠዋት ፀሐይ እንዲያገኙ አረም ይንቀሉ "
            "እና ከግብርና ባለሙያ ጋር አማክረው የሰልፈር ወይም ፀረ-ፈንገስ ርጭት ያድርጉ።"
        )
        advice_en = "Suspected Powdery Mildew. Prune affected leaves, improve airflow, and consult a DA for treatment."
    else:
        disease_am = "ጤናማ ቅጠል ወይም የመጀመሪያ ደረጃ ቀላል ጭንቀት"
        advice_am = (
            "ቅጠሉ በአብዛኛው አረንጓዴና ጤናማ ይመስላል። ነገር ግን የውሃ እጥረት ወይም የነፍሳት ተባይ እንዳይከሰት በየቀኑ ይከታተሉ።"
        )
        advice_en = "Leaf appears mostly healthy. Continue regular monitoring for pests and moisture balance."

    return {
        "valid_leaf": True,
        "disease_am": disease_am,
        "advice_am": advice_am,
        "advice_en": advice_en,
    }


def ask_agronomist_chat(question: str, context: dict):
    """
    የገበሬውን አውድ (የአፈር ዓይነት፣ ሰብል፣ ከፍታ፣ ወቅት እና የአየር ሁኔታ) ተጠቅሞ
    ለአማርኛ እና እንግሊዝኛ ጥያቄዎች ብልህ የግብርና መልስ ይሰጣል።
    """
    q = question.strip().lower()
    crop = context.get("crop", "ሰብል")
    soil = context.get("soil_type", "አፈር")
    zone = context.get("zone_am", "ደብረ ታቦር / ፎገራ")
    season = context.get("season_am", "ወቅቱ")
    rain_5d = context.get("rain_5d_mm", 0.0)
    min_temp = context.get("min_temp_c", 10.0)

    intro = f"📍 **የማሳዎ ሁኔታ ({zone} | {soil} | {crop}):**

"

    if any(k in q for k in ["ቢጫ", "yellow", "መድረቅ", "ጠወለገ", "wilt"]):
        body = (
            "1. **የውሃ መተኛትን ያረጋግጡ፦** በተለይ በጥቁር ዋልካ አፈር ላይ ውሃ ከተኛ ሥሩ አየር ስለሚያጣ ቅጠሉ ቢጫ ይሆናል፤ ወዲያውኑ የውሃ ማፋሰሻ ቦይ ያውጡ።
"
            "2. **የማዳበሪያ እጥረት፦** ውሃ ካልተኛ የናይትሮጅን (UREA) እጥረት ስለሆነ አፈሩ እርጥብ ሲሆን ከፋፍለው ይጨምሩ።
"
            "3. **ተባይ ይፈትሹ፦** የቅጠሉን የታችኛው ክፍል ገልብጠው ክሽክሽ (Aphids) ወይም ትሪፕስ መኖሩን ይመልከቱ።"
        )
    elif any(k in q for k in ["ውርጭ", "frost", "ቅዝቃዜ", "cold"]):
        body = (
            f"በአካባቢዎ ዝቅተኛው የሙቀት ትንበያ **{min_temp}°C** ነው። ውርጭን ለመከላከል፦
"
            "1. **ጉዝጓዝ (Mulching)፦** ችግኞችንና ድንችን በደረቅ ሳር ወይም ጭድ ይሸፍኑ።
"
            "2. **የምሽት ውሃ፦** ውርጭ ይጥላል ተብሎ በሚጠበቅበት ምሽት ቀለል ያለ ውሃ ማጠጣት አፈሩ ሙቀት እንዲይዝ ይረዳል።
"
            "3. **ጭስ ማጨስ፦** በማለዳ ከ11:00 - 12:30 ሰዓት አካባቢ በማሳው ዳርቻ እርጥብ ሳር ማጨስ የውርጭ ጉዳትን ይቀንሳል።"
        )
    elif any(k in q for k in ["ማዳበሪያ", "fertilizer", "ዩሪያ", "urea", "dap", "nps"]):
        rain_warn = (
            f"⚠️ በሚቀጥሉት 5 ቀናት **{rain_5d} ሚ.ሜ** ዝናብ ስለሚጠበቅ ከባድ ዝናብ ካለ ዩሪያ ታጥቦ እንዳይሄድ ዝናቡ ጋብ ሲል ይጨምሩ።"
            if rain_5d >= 25
            else "✅ አሁን ያለው የዝናብ መጠን መካከለኛ ስለሆነ አፈሩ እርጥበት ሲኖረው ማዳበሪያ መጨመር ይችላሉ።"
        )
        body = (
            f"{rain_warn}
"
            "• **ለቀይ አፈር (Nitisol)፦** አፈሩ ኮምጣጣ (Acidic) ሊሆን ስለሚችል የግብርና ኖራ እና የተብላላ ፍግ (Compost) አብረው ይጠቀሙ።
"
            "• **ለጥቁር ዋልካ (Vertisol)፦** ውሃ ሳይተኛ ቦይ አውጥተው ማዳበሪያውን ከአፈር ጋር ያዋህዱ።"
        )
    elif any(k in q for k in ["ሽንኩርት", "onion", "ቲማቲም", "tomato", "ድንች", "potato"]):
        body = (
            f"ለ **{crop}** በ **{season}** ወቅት፦
"
            "• ውሃን ሁልጊዜ **ማለዳ (ከ3:00 ሰዓት በፊት)** ወይም **አመሻሽ (ከ10:00 ሰዓት በኋላ)** ያጠጡ።
"
            "• ቀትር ላይ ማጠጣት ውሃ በትነት እንዲባክንና የፈንገስ በሽታ እንዲስፋፋ ያደርጋል።
"
            "• በቅጠሉ ላይ ነጠብጣብ ካዩ በዚሁ መተግበሪያ ላይ **'🌿 የሰብል በሽታ መመርመሪያ'** ፎቶ አንስተው ይፈትሹ።"
        )
    else:
        body = (
            f"በ **{season}** ወቅት በ **{zone}** አካባቢ ለሚገኘው **{crop}** ማሳዎ፦
"
            "1. **መስኖ፦** የአፈርዎን እርጥበት በፎቶ እየለኩ AI የሚሰጠውን የውሃ መጠን ይከተሉ።
"
            "2. **አረምና ቦይ፦** አረም በወቅቱ ያጽዱ፤ ዝናብ ሲበዛ የውሃ ማፋሰሻ ቦይ ይክፈቱ።
"
            "3. **በሽታ ካለ፦** የታመመ ቅጠል ካዩ ፎቶ አንስተው በሽታውን እንዲለይልዎ ያድርጉ።"
        )

    return intro + body
