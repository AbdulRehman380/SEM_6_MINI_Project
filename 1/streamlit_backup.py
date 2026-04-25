import streamlit as st
import pickle
import numpy as np
import pandas as pd
import sqlite3
import matplotlib.pyplot as plt

# ================= PAGE CONFIG =================
st.set_page_config(page_title="🌍 Climate AI Dashboard", layout="wide")

# ================= LIGHT UI =================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f5f7fa, #c3cfe2);
    color: #111;
}
.glass {
    background: rgba(255,255,255,0.95);
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0 8px 20px rgba(0,0,0,0.1);
    margin-bottom: 20px;
}
h1,h2,h3 { color:#222; }
label { color:#111 !important; font-weight:bold; }
.stButton>button {
    background: linear-gradient(45deg,#007bff,#00c6ff);
    color:white;
    border-radius:10px;
}
section[data-testid="stSidebar"] {
    background:#ffffff;
}
</style>
""", unsafe_allow_html=True)

# ================= DATABASE =================
conn = sqlite3.connect("users.db", check_same_thread=False)
c = conn.cursor()
c.execute("CREATE TABLE IF NOT EXISTS users(username TEXT UNIQUE, password TEXT)")
conn.commit()

# ================= LOAD MODELS =================
@st.cache_resource
def load_models():
    try:
        rf = pickle.load(open("models/random_forest_model.pkl", "rb"))
        log = pickle.load(open("models/logistic_regression_model.pkl", "rb"))
        return rf, log
    except:
        return None, None

rf_model, log_model = load_models()

if rf_model is None:
    st.error("❌ Models not found! Check 'models/' folder")
    st.stop()

# ================= TARGETS =================
targets = [
    'LandAvgTemp','AvgTempUncertainty','MaxTemp','MaxTempUncertainty',
    'MinTemp','MinTempUncertainty','LandOceanAvgTemp','OceanUncertainty'
]

# ================= SESSION =================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# ================= AUTH =================
def register_user(u,p):
    try:
        c.execute("INSERT INTO users VALUES (?,?)",(u,p))
        conn.commit()
        return True
    except:
        return False

def login_user(u,p):
    c.execute("SELECT * FROM users WHERE username=? AND password=?",(u,p))
    return c.fetchone()

# ================= SIDEBAR =================
st.sidebar.title("🌍 Climate AI")

if st.session_state.logged_in:
    menu = st.sidebar.radio("Menu",["Dashboard","Prediction","Logout"])
else:
    menu = st.sidebar.radio("Menu",["Login","Register"])

# ================= REGISTER =================
if menu=="Register":
    st.markdown('<div class="glass">',unsafe_allow_html=True)
    st.title("📝 Register")
    u=st.text_input("Username")
    p=st.text_input("Password",type="password")
    if st.button("Create Account"):
        if register_user(u,p):
            st.success("✅ Account created!")
        else:
            st.error("❌ Username exists!")
    st.markdown('</div>',unsafe_allow_html=True)

# ================= LOGIN =================
elif menu=="Login":
    st.markdown('<div class="glass">',unsafe_allow_html=True)
    st.title("🔐 Login")
    u=st.text_input("Username")
    p=st.text_input("Password",type="password")
    if st.button("Login"):
        if login_user(u,p):
            st.session_state.logged_in=True
            st.success("Login successful")
            st.rerun()
        else:
            st.error("Invalid credentials")
    st.markdown('</div>',unsafe_allow_html=True)

# ================= DASHBOARD =================
elif menu=="Dashboard":
    st.markdown('<div class="glass">',unsafe_allow_html=True)

    st.title("🌍 Climate Prediction Dashboard")

    st.write("""
    This application predicts global temperature patterns using Machine Learning models.
    It helps analyze climate trends and understand how temperature changes over time.
    """)

    # IMAGE 1
    st.image(
        "https://images.unsplash.com/photo-1509395176047-4a66953fd231",
        use_container_width=True
    )

    # ABOUT
    st.subheader("📘 About Climate Change")
    st.write("""
    Climate change refers to long-term shifts in temperatures and weather patterns.
    These changes are mainly caused by human activities like burning fossil fuels,
    deforestation, and industrial processes.

    Effects include:
    - 🌊 Sea level rise
    - 🌪️ Extreme weather
    - 🌱 Agricultural impact
    - ❄️ Glacier melting
    """)

    # FEATURES
    st.subheader("⚙️ Key Features")
    st.write("""
    ✔ Predict multiple temperature values  
    ✔ Machine Learning based system  
    ✔ Data visualization (charts)  
    ✔ User authentication  
    ✔ Interactive UI  
    """)

    # METRICS
    st.subheader("📊 Quick Insights")
    col1, col2, col3 = st.columns(3)
    col1.metric("Model", "Random Forest")
    col2.metric("Outputs", "8 Parameters")
    col3.metric("Type", "Regression + Classification")

    # IMAGE 2
    st.image(
        "https://images.unsplash.com/photo-1472214103451-9374bd1c798e",
        use_container_width=True
    )

    st.markdown('</div>',unsafe_allow_html=True)

# ================= PREDICTION =================
elif menu=="Prediction":
    st.markdown('<div class="glass">',unsafe_allow_html=True)
    st.title("🌡️ Temperature Prediction")

    col1,col2,col3=st.columns(3)

    with col1:
        year=st.text_input("Enter Year (e.g. 2000)")
    with col2:
        month=st.text_input("Enter Month (1-12)")
    with col3:
        day=st.text_input("Enter Day (1-31)")

    if st.button("Predict 🚀"):

        try:
            year=int(year)
            month=int(month)
            day=int(day)
        except:
            st.error("❌ Enter valid numeric values")
            st.stop()

        input_data=np.array([[year,month,day]])

        rf_pred=rf_model.predict(input_data)[0]
        log_pred=log_model.predict(input_data)[0]

        st.success("Prediction Completed!")

        # TABLE
        df=pd.DataFrame([rf_pred],columns=targets)
        st.dataframe(df)

        # LINE CHART
        st.subheader("📈 Trend Chart")
        fig,ax=plt.subplots()
        ax.plot(targets,rf_pred,marker='o',color='blue')
        plt.xticks(rotation=45)
        st.pyplot(fig)

        # PIE CHART
        st.subheader("🥧 Distribution")
        colors=['#007bff','#ff4b5c','#28c76f','#ff9f43',
                '#7367f0','#00cfe8','#f9ed69','#ea5455']
        fig2,ax2=plt.subplots()
        ax2.pie(np.abs(rf_pred),labels=targets,autopct='%1.1f%%',colors=colors)
        st.pyplot(fig2)

        # VALUES
        st.subheader("🌡️ Temperature Values")
        for i,col in enumerate(targets):
            st.write(f"{col}: {rf_pred[i]:.2f}")

        # CLASSIFICATION
        st.subheader("📌 Category Output")
        st.dataframe(pd.DataFrame([log_pred],columns=targets))

    st.markdown('</div>',unsafe_allow_html=True)

# ================= LOGOUT =================
elif menu=="Logout":
    st.session_state.logged_in=False
    st.success("Logged out")
    st.rerun()