import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import oracledb
from PIL import Image
import tempfile
import requests
from streamlit_js_eval import streamlit_js_eval
from skimage.metrics import structural_similarity as ssim
import threading

# =========================================================
# GLOBALS & LOCKS
# =========================================================
live_data = {
    "total_count": 0,
    "severity": "Low"
}
live_lock = threading.Lock()

# =========================================================
# PAGE CONFIG & CSS
# =========================================================
st.set_page_config(
    page_title="SRIM Dashboard",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a professional look
st.markdown("""
<style>
    /* Typography & Headers */
    .main-title {font-size: 2.5rem; font-weight: 800; color: #1E3A8A; margin-bottom: 0px;}
    .sub-title {font-size: 1.2rem; color: #64748B; margin-bottom: 2rem;}
    .section-title {font-size: 1.5rem; font-weight: 600; color: #0F172A; margin-top: 1.5rem; margin-bottom: 1rem;}
    
    /* Metrics container styling */
    div[data-testid="metric-container"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1);
    }
    
    /* Upload boxes */
    .stFileUploader > div > div {
        background-color: #F1F5F9;
        border-radius: 10px;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0F172A;
    }
    [data-testid="stSidebar"] * {
        color: #F8FAFC !important;
    }
    [data-testid="stSidebar"] .stRadio > div {
        gap: 1.2rem;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL
# =========================================================
@st.cache_resource
def load_model():
    # Caching the model so it doesn't reload on every UI refresh
    return YOLO("runs/detect/train4/weights/best.pt")

model = load_model()

# =========================================================
# ORACLE CONNECTION (THICK MODE)
# =========================================================
@st.cache_resource
def init_db():
    try:
        oracledb.init_oracle_client(lib_dir=r"C:\oraclexe\instantclient_19_29")
        connection = oracledb.connect(
            user="system",
            password="oraclE",
            dsn="localhost:1521/XE"
        )
        return connection
    except Exception as e:
        st.error(f"Database Connection Error: {e}")
        return None

connection = init_db()
if connection:
    cursor = connection.cursor()

# =========================================================
# UTILITY FUNCTIONS
# =========================================================
def calculate_severity(area):
    if area < 10000:
        return "Low"
    elif area < 30000:
        return "Medium"
    return "High"

def get_browser_location():
    location = streamlit_js_eval(
        js_expressions="""
        new Promise((resolve) => {
            navigator.geolocation.getCurrentPosition(
                (position) => {
                    resolve({
                        lat: position.coords.latitude,
                        lon: position.coords.longitude
                    });
                },
                () => resolve(null)
            );
        });
        """,
        key="geo",
    )
    if location and isinstance(location, dict):
        return location["lat"], location["lon"]
    return None, None

def save_to_db(lat, lon, count, severity, status="Pending"):
    if not connection:
        st.error("No Database Connection!")
        return
    now = datetime.now()
    cursor.execute("""
        INSERT INTO pothole_reports
        (latitude, longitude, report_date, report_time, pothole_count, severity, maintenance_status)
        VALUES (:1, :2, :3, :4, :5, :6, :7)
    """, (
        lat, lon, now.date(), now.strftime("%H:%M:%S"),
        count, severity, status
    ))
    connection.commit()

def is_same_road(img1, img2):
    img1 = cv2.resize(img1, (300, 300))
    img2 = cv2.resize(img2, (300, 300))
    diff = cv2.absdiff(img1, img2)
    return diff.mean() < 40 

def is_pothole_present(img):
    results = model(img)
    return len(results[0].boxes) > 0

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown("## 🛣️ SRIM System")
    st.caption("Smart Road Infrastructure Monitoring")
    st.divider()
    
    mode = st.radio(
        "Navigation",
        [
            "📷 Image Detection",
            "🎥 Video Detection",
            "🔴 Live Camera",
            "✅ Repair Verification",
            "🗺️ Map Dashboard",
            "📊 Report & Alerts"
        ],
        label_visibility="collapsed"
    )
    st.divider()
    st.info("Ensure location permissions are enabled in your browser for GPS tracking.")

# =========================================================
# HEADER
# =========================================================
st.markdown('<div class="main-title">Smart Road Infrastructure Monitoring</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">AI-Powered Pothole Detection and Road Maintenance System</div>', unsafe_allow_html=True)

# =========================================================
# IMAGE DETECTION
# =========================================================
if mode == "📷 Image Detection":
    st.markdown('<div class="section-title">Static Image Analysis</div>', unsafe_allow_html=True)

    with st.container(border=True):
        uploaded_file = st.file_uploader("Drop a road image here to scan for defects", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        with st.spinner('Analyzing road surface...'):
            image = Image.open(uploaded_file)
            image_np = np.array(image)

            results = model(image_np)
            annotated = results[0].plot()

            pothole_count = len(results[0].boxes)
            severity = "Low"

            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                area = (x2 - x1) * (y2 - y1)
                severity = calculate_severity(area)

        # UI Layout: Results
        st.markdown('<div class="section-title">Detection Results</div>', unsafe_allow_html=True)
        
        # Display images side by side
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(image, caption="Original Image", use_container_width=True)
        with img_col2:
            st.image(annotated, caption="YOLOv8 Detected Image", use_container_width=True)

        st.divider()
        
        # Display Metrics
        met_col1, met_col2, met_col3 = st.columns(3)
        met_col1.metric("Potholes Detected", pothole_count)
        met_col2.metric("Estimated Severity", severity, delta_color="inverse")
        
        lat, lon = get_browser_location()
        if lat and lon:
            met_col3.metric("GPS Coordinates", f"{lat:.4f}, {lon:.4f}")
        else:
            met_col3.metric("GPS Coordinates", "Fetching...")

        # Action Buttons
        if pothole_count > 0:
            if lat and lon:
                if st.button("💾 Log Detection to Database", type="primary", use_container_width=True):
                    save_to_db(lat, lon, pothole_count, severity)
                    st.success("✅ Threat logged successfully to Oracle DB!")
            else:
                st.warning("⚠ Please allow browser location access to log this detection.")

# =========================================================
# VIDEO DETECTION
# =========================================================
elif mode == "🎥 Video Detection":
    st.markdown('<div class="section-title">Video Feed Analysis</div>', unsafe_allow_html=True)

    with st.container(border=True):
        video_file = st.file_uploader("Upload Dashcam or Drone Video", type=["mp4", "avi"])

    if video_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(video_file.read())

        cap = cv2.VideoCapture(tfile.name)
        
        st.markdown("### Processing Video...")
        stframe = st.empty()
        
        # Metrics placeholders
        met_col1, met_col2 = st.columns(2)
        count_metric = met_col1.empty()
        sev_metric = met_col2.empty()

        total_potholes = 0
        severity = "Low"

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame)
            annotated = results[0].plot()

            pothole_count = len(results[0].boxes)
            total_potholes += pothole_count

            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                area = (x2 - x1) * (y2 - y1)
                severity = calculate_severity(area)

            # Update UI dynamically
            stframe.image(annotated, channels="BGR", use_container_width=True)
            count_metric.metric("Total Cumulative Potholes", total_potholes)
            sev_metric.metric("Current Severity", severity)

        cap.release()
        st.success("✅ Video processing complete.")

        if total_potholes > 0:
            lat, lon = get_browser_location()
            if lat and lon:
                if st.button("💾 Save Final Video Report to Database", type="primary", use_container_width=True):
                    save_to_db(lat, lon, total_potholes, severity)
                    st.success("✅ Video Data Saved Successfully")

# =========================================================
# LIVE CAMERA
# =========================================================
elif mode == "🔴 Live Camera":
    st.markdown('<div class="section-title">Real-Time Dashcam Detection</div>', unsafe_allow_html=True)
    st.info("Grant camera permissions when prompted to start live detection.")

    from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
    import av

    class VideoProcessor(VideoProcessorBase):
        def __init__(self):
            self.max_count = 0
            self.severity = "Low"

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            results = model(img, conf=0.3, verbose=False)
            annotated = results[0].plot()

            frame_count = len(results[0].boxes)

            if frame_count > self.max_count:
                self.max_count = frame_count

                for box in results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0]
                    area = (x2 - x1) * (y2 - y1)
                    self.severity = calculate_severity(area)

            return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    col1, col2 = st.columns([2, 1])
    
    with col1:
        ctx = webrtc_streamer(
            key="live",
            video_processor_factory=VideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True
        )

    with col2:
        st.markdown("### Session Stats")
        live_count = 0
        live_severity = "Low"

        if ctx.video_processor:
            live_count = ctx.video_processor.max_count
            live_severity = ctx.video_processor.severity

        st.metric("Max Potholes Seen", live_count)
        st.metric("Highest Severity", live_severity)

        # ✨ FIX: Fetch location outside the button block so it has time to resolve
        lat, lon = get_browser_location()

        if st.button("💾 Save Session Data", type="primary", use_container_width=True):
            if live_count > 0:
                # If GPS permission is denied, fallback to IP (though less accurate)
                if not lat or not lon:
                    import geocoder
                    g = geocoder.ip("me")
                    if g.latlng:
                        lat, lon = g.latlng
                        
                if lat and lon:
                    save_to_db(lat, lon, live_count, live_severity)
                    st.success("✅ Session data saved to dashboard!")
                else:
                    st.error("⚠ Location not available.")
            else:
                st.warning("No potholes detected yet in this session.")
            

# =========================================================
# REPAIR VERIFICATION
# =========================================================
elif mode == "✅ Repair Verification":
    st.markdown('<div class="section-title">Maintenance & Repair Verification</div>', unsafe_allow_html=True)
    st.write("Upload images from before and after the maintenance crew's repair work to automatically verify the fix.")

    col_b, col_a = st.columns(2)
    with col_b:
        before = st.file_uploader("Upload BEFORE Repair Image", type=["jpg", "png"], key="before")
    with col_a:
        after = st.file_uploader("Upload AFTER Repair Image", type=["jpg", "png"], key="after")

    if before and after:
        st.divider()
        before_img = np.array(Image.open(before))
        after_img = np.array(Image.open(after))

        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(before_img, caption="Condition: BEFORE", use_container_width=True)
        with img_col2:
            st.image(after_img, caption="Condition: AFTER", use_container_width=True)

        with st.status("Verifying Repair Status...", expanded=True) as status:
            st.write("Checking location match...")
            # 1️⃣ Same road check
            if not is_same_road(before_img, after_img):
                status.update(label="Verification Failed", state="error")
                st.error("⚠ Images appear to be from DIFFERENT roads. Verification aborted.")
            else:
                st.write("Location match confirmed. Analyzing original condition...")
                # 2️⃣ Check pothole existed before
                before_pothole = is_pothole_present(before_img)

                if not before_pothole:
                    status.update(label="Invalid Comparison", state="error")
                    st.warning("⚠ No pothole detected in the BEFORE image. Invalid repair comparison.")
                else:
                    st.write("Original pothole confirmed. Analyzing repair quality...")
                    # 3️⃣ Check pothole after repair
                    after_pothole = is_pothole_present(after_img)

                    if after_pothole:
                        status.update(label="Repair Incomplete", state="error")
                        st.error("❌ Repair Incomplete: Pothole or defect still detected in the AFTER image.")
                    else:
                        status.update(label="Repair Verified", state="complete")
                        st.success("✅ Verification Passed: Road surface successfully restored.")
                        
                        lat, lon = get_browser_location()
                        if lat and lon:
                            if st.button("🔄 Update Status in Database to 'Repaired'", type="primary", use_container_width=True):
                                save_to_db(lat, lon, 0, "Low", status="Repaired")
                                st.balloons()
                                st.success("Database updated successfully!")

# =========================================================
# MAP DASHBOARD
# =========================================================
elif mode == "🗺️ Map Dashboard":
    st.markdown('<div class="section-title">Geospatial Threat Map</div>', unsafe_allow_html=True)

    import folium
    from streamlit_folium import st_folium
    from folium.plugins import MarkerCluster
    
    if connection:
        # Note: Added visual styling to the query output without altering the logic you provided.
        cursor.execute("""
        SELECT *
        FROM (
            SELECT latitude, longitude, pothole_count, severity, 
                   report_date, report_time
            FROM pothole_reports
            ORDER BY report_date DESC, report_time DESC
        )
        WHERE ROWNUM = 1
        """)
        rows = cursor.fetchall()

        if not rows:
            st.info("No geospatial records found in the database yet.")
        else:
            with st.container(border=True):
                m = folium.Map(location=[rows[0][0], rows[0][1]], zoom_start=14)
                cluster = MarkerCluster().add_to(m)

                for lat, lon, count, severity, r_date, r_time in rows:
                    color = "green"
                    if severity == "Medium":
                        color = "orange"
                    elif severity == "High":
                        color = "red"

                    popup_html = f"""
                    <div style="width:250px; font-family: sans-serif;">
                        <h4 style="margin-bottom: 5px; color: #1E3A8A;">📍 Defect Report</h4>
                        <hr style="margin: 5px 0;">
                        <b>Coordinates:</b> {lat:.4f}, {lon:.4f}<br>
                        <b>Date/Time:</b> {r_date} | {r_time}<br>
                        <b>Pothole Count:</b> <span style="color: {color}; font-weight: bold;">{count}</span><br>
                        <b>Severity Level:</b> <span style="color: {color}; font-weight: bold;">{severity}</span>
                    </div>
                    """

                    folium.Marker(
                        [lat, lon],
                        popup=folium.Popup(popup_html, max_width=300),
                        icon=folium.Icon(color=color, icon="info-sign")
                    ).add_to(cluster)

                # Render Map full width
                st_folium(m, width=1200, height=600, returned_objects=[])
    else:
        st.error("Map Dashboard is unavailable due to database connection issues.")
        
# =========================================================
# REPORT & ALERT MODULE
# =========================================================
elif mode == "📊 Report & Alerts":

    st.markdown('<div class="section-title">Generate Reports & Send Alerts</div>', unsafe_allow_html=True)

    import pandas as pd
    import yagmail

    if connection:

        cursor.execute("""
        SELECT latitude, longitude, pothole_count, severity,
               report_date, report_time, maintenance_status
        FROM pothole_reports
        ORDER BY report_time DESC
        """)

        rows = cursor.fetchall()

        if not rows:
            st.warning("No data available in database.")
        else:

            columns = [
                "Latitude",
                "Longitude",
                "Pothole Count",
                "Severity",
                "Date",
                "Time",
                "Status"
            ]

            df = pd.DataFrame(rows, columns=columns)

            st.dataframe(df)

            # -------------------------------------------------
            # EXCEL REPORT
            # -------------------------------------------------
            if st.button("Generate Excel Report"):

                excel_file = "pothole_report.xlsx"
                df.to_excel(excel_file, index=False)

                st.success("Excel Report Generated")

                with open(excel_file, "rb") as file:
                    st.download_button(
                        label="Download Excel",
                        data=file,
                        file_name="pothole_report.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )

            # -------------------------------------------------
            # PDF REPORT
            # -------------------------------------------------
            if st.button("Generate PDF Report"):

                from reportlab.lib.pagesizes import letter
                from reportlab.pdfgen import canvas

                pdf_file = "pothole_report.pdf"

                c = canvas.Canvas(pdf_file, pagesize=letter)
                y = 750

                c.setFont("Helvetica", 10)

                for row in rows:
                    text = f"{row}"
                    c.drawString(50, y, text)
                    y -= 20

                    if y < 50:
                        c.showPage()
                        y = 750

                c.save()

                st.success("PDF Report Generated")

                with open(pdf_file, "rb") as file:
                    st.download_button(
                        label="Download PDF",
                        data=file,
                        file_name="pothole_report.pdf",
                        mime="application/pdf"
                    )
            
            
            # -------------------------------------------------
            # SEND EMAIL
            # -------------------------------------------------
                    
            import smtplib
            from email.message import EmailMessage
            def send_email(receiver_email, file_path):
                sender_email = "healthassistant.project@gmail.com"
                #app_password = "tqnxihwjwlgegaqy" dola khck lezt xspw
                app_password = "dolakhckleztxspw"

                msg = EmailMessage()
                msg["Subject"] = "SRIM Pothole Monitoring Report"
                msg["From"] = sender_email
                msg["To"] = receiver_email

                msg.set_content("Attached is the SRIM pothole monitoring report.")

                # Attach Excel file
                with open(file_path, "rb") as f:
                    file_data = f.read()
                    file_name = f.name

                msg.add_attachment(
                    file_data,
                    maintype="application",
                    subtype="octet-stream",
                    filename=file_name
                )

                with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
                    smtp.login(sender_email, app_password)
                    smtp.send_message(msg)
                    
            st.markdown("### 📱 Send Email Alert")       
            email = st.text_input("Enter Authority Email")

            if st.button("Send Email Report"):
                try:
                    send_email(email, "pothole_report.xlsx")
                    st.success("Report Sent Successfully")

                except Exception as e:
                    st.error(f"Email Failed: {e}")
    else:
        st.error("Database not connected.")