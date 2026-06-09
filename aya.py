import streamlit as st
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import cv2  # مكتبة تشغيل الكاميرا ومعالجة الصور

# إعدادات الصفحة
st.set_page_config(page_title="AquaGuard IoT Dashboard", layout="wide")

st.title("🌊 AquaGuard - Smart Control Center & Real-Time AI Vision")
st.markdown("---")

# 1. بيانات المحاكاة المستلمة من الـ API
mock_response = {
  "system_status": "CRITICAL",
  "analytics": {
    "minimum_do_mg_L": 3.2,
    "average_temperature_C": 28.82,
    "average_ph": 6.88
  },
  "actuator_commands": ["TRIGGER_AERATORS_HIGH_SPEED"],
  "heatmap_mesh": [
      [7.0, 7.1, 7.1, 7.1, 7.1, 7.0, 6.9, 6.8, 6.6, 6.5],
      [7.0, 7.2, 7.2, 7.2, 7.1, 6.9, 6.7, 6.5, 6.4, 6.5],
      [7.1, 7.2, 7.3, 7.3, 7.1, 6.8, 6.6, 6.4, 6.3, 6.4],
      [7.1, 7.2, 7.4, 7.4, 7.0, 6.6, 6.3, 3.2, 3.4, 6.3], # السنتر الخطر
      [7.1, 7.2, 7.4, 7.4, 7.0, 6.6, 6.3, 3.5, 3.6, 6.4],
      [7.1, 7.2, 7.3, 7.3, 7.1, 6.7, 6.4, 4.0, 4.5, 6.5],
      [7.0, 7.1, 7.2, 7.2, 7.1, 6.9, 6.6, 5.2, 5.5, 6.6],
      [6.9, 7.0, 7.1, 7.1, 7.0, 6.8, 6.5, 5.8, 6.0, 6.6]
  ]
}

status = mock_response["system_status"]
analytics = mock_response["analytics"]
commands = mock_response["actuator_commands"]
mesh_data = np.array(mock_response["heatmap_mesh"])

# ================= الجزء الأول: كروت القراءات (KPIs) =================
col1, col2, col3, col4 = st.columns(4)
with col1:
    if status == "CRITICAL": st.error(f"🚨 SYSTEM STATUS: {status}")
    else: st.success(f"✅ SYSTEM STATUS: {status}")
with col2:
    st.metric(label="📉 Min Dissolved Oxygen", value=f"{analytics['minimum_do_mg_L']} mg/L", delta="-1.8 mg/L", delta_color="inverse")
with col3:
    st.metric(label="🌡️ Average Water Temp", value=f"{analytics['average_temperature_C']} °C", delta="+1.2 °C")
with col4:
    st.metric(label="🧪 Average Water pH", value=f"{analytics['average_ph']}", delta="-0.2")

st.markdown("---")

# ================= الجزء الثاني: تقسيم الشاشة (فيديو + خريطة) =================
# تقسيم الشاشة لعمودين كبار بالتساوي
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("📷 Real-Time Camera Feed (Computer Vision Node)")
    
    # إضافة زرار تفاعلي في الشاشة لتشغيل/إيقاف الكاميرا
    run_cam = st.checkbox("▶️ Turn On Real-Time Video Stream", value=True)
    
    # مكان مخصص لعرض إطارات الفيديو الحي
    frame_placeholder = st.empty()
    
    st.success("🤖 **AI Target Focus:** CAMERA ALIGNED TO CENTER ZONE")
    st.markdown("*الكاميرا مبرمجة لمراقبة سلوك الأسماك وحركتها فوق البؤرة الميتة لحساب مؤشرات الإجهاد (Stress Index).*")

with right_col:
    st.subheader("📍 Spatial Dissolved Oxygen Heatmap")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(mesh_data, annot=False, cmap="RdYlGn", vmin=3.0, vmax=7.5, ax=ax, cbar_kws={'label': 'DO (mg/L)'})
    ax.scatter(7, 3, color='blue', s=200, marker='o', edgecolor='white', linewidth=2, label='Camera Stream Focus')
    ax.legend(loc='upper left')
    st.pyplot(fig)
    
    st.markdown("---")
    st.subheader("⚙️ Hardware Response")
    for cmd in commands:
        st.info(f"⚡ **Action:** `{cmd}` -> Aerators Activated at Max Speed.")

# ================= الجزء الثالث: تشغيل البث المباشر في الخلفية =================
if run_cam:
    # فتح الكاميرا الافتراضية للجهاز (رقم 0 هو كاميرا اللاب توب أو الـ USB الموصلة)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        st.warning("⚠️ لم يتم العثور على كاميرا متصلة. تأكدي من توصيلها أو السماح بالوصول إليها.")
    
    while cap.isOpened() and run_cam:
        ret, frame = cap.read()
        if not ret:
            st.write("فشل في لقط الفيديو.")
            break
            
        # تحويل الألوان لأن OpenCV يقرأ بصيغة BGR و Streamlit يعرض بصيغة RGB
        frame_rgb = cv2.cvtColor(frame, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # حقن الصورة الحية داخل الـ placeholder اللي عملناه فوق
        frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
        
    cap.release()