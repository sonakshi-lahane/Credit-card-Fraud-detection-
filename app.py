
import streamlit as st
import pandas as pd
import joblib
import datetime
import time

# --- Page Config ---
st.set_page_config(
    page_title="FraudGuard | AI Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
# --- Custom CSS ---
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

local_css("style.css")

# --- Load Artifacts ---
@st.cache_resource
def load_artifacts():
    model = joblib.load("fraud_detection_model.jb")
    encoder = joblib.load("label_encoder.jb")
    feature_names = joblib.load("feature_names.jb")
    return model, encoder, feature_names

try:
    model, encoder, feature_names = load_artifacts()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()

# --- Sidebar ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2058/2058768.png", width=80)
    st.title("FraudGuard")
    st.markdown("### AI-Powered Security")
    st.info("This system uses advanced machine learning to detect fraudulent transactions in real-time.")
    st.markdown("---")
    st.caption("v1.0.0 | Secure Environment")

# --- Main Content ---
st.title("FraudGuard System")

# Create Tabs
tab1, tab2 = st.tabs(["🔍 Analysis", "📂 Dataset"])

with tab1:
    st.markdown("Provide transaction details below to verify legitimacy.")

    # Form Layout
    with st.form("fraud_detection_form"):
        # Section 1: Transaction Basics
        st.subheader("💳 Transaction Details")
        c1, c2, c3 = st.columns(3)
        with c1:
            cc_num = st.text_input("Credit Card Number", help="Full credit card number")
        with c2:
            amt = st.number_input("Amount ($)", min_value=0.0, format="%.2f")
        with c3:
            unix_time_input = st.date_input("Transaction Date", value=datetime.date(2019, 1, 1))
            
        c4, c5, c6 = st.columns(3)
        with c4:
            hour = st.slider("Hour of Day", 0, 23, 12)
        with c5:
            category_classes = list(encoder['category'].classes_)
            category = st.selectbox("Category", category_classes)
        with c6:
            merchant_classes = list(encoder['merchant'].classes_)
            merchant = st.selectbox("Merchant", merchant_classes)

        st.markdown("---")

        # Section 2: Personal & Location info
        st.subheader("📍 Customer & Location")
        c7, c8, c9 = st.columns(3)
        with c7:
            gender_classes = list(encoder['gender'].classes_)
            gender = st.selectbox("Gender", gender_classes)
        with c8:
            job_classes = list(encoder['job'].classes_)
            job = st.selectbox("Job", job_classes)
        with c9:
            city_pop = st.number_input("City Population", min_value=0, value=1000)

        c10, c11, c12 = st.columns(3)
        with c10:
            city_classes = list(encoder['city'].classes_)
            city = st.selectbox("City", city_classes)
        with c11:
            state_classes = list(encoder['state'].classes_)
            state = st.selectbox("State", state_classes)
        with c12:
            zip_code = st.number_input("Zip Code", min_value=0, value=10001)

        c13, c14 = st.columns(2)
        with c13:
            lat = st.number_input("Customer Latitude", format="%.6f", value=0.0)
        with c14:
            long = st.number_input("Customer Longitude", format="%.6f", value=0.0)
            
        st.markdown("---")
        
         # Section 3: Merchant Location
        st.subheader("🏪 Merchant Location")
        c15, c16 = st.columns(2)
        with c15:
            merch_lat = st.number_input("Merchant Latitude", format="%.6f", value=0.0)
        with c16:
            merch_long = st.number_input("Merchant Longitude", format="%.6f", value=0.0)

        # Submit Button
        submitted = st.form_submit_button("Analyze Transaction")

with tab2:
    st.subheader("📊 Transaction Dataset")
    st.markdown("Explore the underlying dataset used to train the fraud detection model.")
    
    @st.cache_data
    def load_data():
        # Load a larger sample to ensure we have mixed classes, or efficient loading
        # For demo purposes, we'll read a chunk. 
        # In production, you'd likely query a database.
        return pd.read_csv("dataset.csv", nrows=5000)
    
    try:
        df = load_data()
        
        # Split data
        fraud_df = df[df['is_fraud'] == 1]
        verified_df = df[df['is_fraud'] == 0]
        
        # Sub-tabs for separation
        subtab1, subtab2 = st.tabs(["🚨 Fraud Transactions", "✅ Verified Transactions"])
        
        with subtab1:
            st.markdown(f"### Found {len(fraud_df)} Fraudulent Transactions (in sample)")
            st.dataframe(fraud_df, use_container_width=True)
            if not fraud_df.empty:
               st.caption("These transactions are marked with `is_fraud = 1`")
            else:
               st.info("No fraud transactions found in the current sample subset.")

        with subtab2:
            st.markdown(f"### Found {len(verified_df)} Verified Transactions (in sample)")
            st.dataframe(verified_df, use_container_width=True)
            st.caption("These transactions are marked with `is_fraud = 0`")
            
    except Exception as e:
        st.error(f"Error loading dataset: {e}")

# --- Processing ---
if submitted:
    if cc_num:
        try:
             # Calculate unix_time
            trans_date = datetime.datetime.combine(unix_time_input, datetime.time(hour, 0))
            unix_time = int(time.mktime(trans_date.timetuple()))

            # Prepare Data
            input_dict = {
                'cc_num': int(cc_num) if cc_num.isdigit() else 0,
                'merchant': merchant,
                'category': category,
                'amt': amt,
                'gender': gender,
                'city': city,
                'state': state,
                'zip': zip_code,
                'lat': lat,
                'long': long,
                'city_pop': city_pop,
                'job': job,
                'unix_time': unix_time,
                'merch_lat': merch_lat,
                'merch_long': merch_long
            }
            
            input_data = pd.DataFrame([input_dict])
            
            # Encode
            categorical_cols = ['merchant', 'category', 'gender', 'city', 'state', 'job']
            for col in categorical_cols:
                try:
                    input_data[col] = encoder[col].transform([input_data[col][0]])
                except ValueError:
                    input_data[col] = -1 
            
            # Reorder
            input_data = input_data[feature_names]
            
            # Predict
            with st.spinner("Analyzing transaction patterns..."):
                time.sleep(0.5) # UX delay
                prediction = model.predict(input_data)[0]
            
            # Display Result
            if prediction == 1:
                st.error("🚨 FRAUD DETECTED")
                st.markdown("""
                <div style='background-color: #ffebee; padding: 20px; border-radius: 10px; border-left: 5px solid #ef5350;'>
                    <h3 style='color: #c62828; margin:0;'>Transaction Flagged High Risk</h3>
                    <p style='color: #b71c1c;'>This transaction matches known fraud patterns. Immediate verification required.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.success("✅ TRANSACTION VERIFIED")
                st.markdown("""
                <div style='background-color: #e8f5e9; padding: 20px; border-radius: 10px; border-left: 5px solid #66bb6a;'>
                    <h3 style='color: #2e7d32; margin:0;'>Transaction Authorized</h3>
                    <p style='color: #1b5e20;'>No suspicious activity detected.</p>
                </div>
                """, unsafe_allow_html=True)
                
        except Exception as e:
            st.error(f"Analysis failed: {str(e)}")
    else:
        if not cc_num:
             st.warning("Please enter a valid Credit Card Number to proceed.")
