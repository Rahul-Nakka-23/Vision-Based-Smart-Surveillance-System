import streamlit as st
import pandas as pd
import os
import sys

# Add parent directory to path so we can import config
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

st.set_page_config(
    page_title="Surveillance Dashboard",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Autonomous Surveillance Dashboard")
st.markdown("Real-time monitoring and event logging using Deep Learning.")

# Load CSV Data
@st.cache_data(ttl=5) # Refresh data every 5 seconds
def load_data():
    if os.path.exists(config.CSV_LOG_PATH):
        try:
            df = pd.read_csv(config.CSV_LOG_PATH)
            return df
        except Exception as e:
            st.error(f"Error reading CSV: {e}")
            return pd.DataFrame()
    else:
        return pd.DataFrame()

df = load_data()

# --- KPIs ---
st.subheader("System Overview")

if not df.empty:
    total_events = len(df)
    intrusion_events = len(df[df['Event_Type'] == 'Intrusion'])
    loitering_events = len(df[df['Event_Type'] == 'Loitering'])
    crowd_events = len(df[df['Event_Type'] == 'Overcrowding'])
    violence_events = len(df[df['Event_Type'] == 'Violence_Detected'])

    # Add 5th column dynamically 
    col1, col2, col3, col4, col5 = st.columns(5)
    
    col1.metric("Total Alerts", total_events)
    col2.metric("Intrusions", intrusion_events)
    col3.metric("Loitering", loitering_events)
    col4.metric("Overcrowding", crowd_events)
    col5.metric("Violence🚨", violence_events)

    # --- Data Filtering & Display ---
    st.markdown("---")
    st.subheader("Event History")
    
    # Filter by Event Type
    event_types = df['Event_Type'].unique().tolist()
    event_types.insert(0, "All")
    selected_type = st.selectbox("Filter by Event Type:", event_types)
    
    if selected_type != "All":
        filtered_df = df[df['Event_Type'] == selected_type]
    else:
        filtered_df = df
        
    st.dataframe(filtered_df.iloc[::-1], use_container_width=True) # Show newest first

    # --- Image Playback ---
    st.markdown("---")
    st.subheader("Alert Snapshot Viewer")
    
    # Select an event to view
    if not filtered_df.empty:
        event_options = filtered_df['Timestamp'].tolist()
        selected_event_time = st.selectbox("Select Event Timestamp to View Image:", event_options[::-1])
        
        # Get row corresponding to selected timestamp
        selected_row = filtered_df[filtered_df['Timestamp'] == selected_event_time].iloc[0]
        img_path = selected_row['Image_Path']
        
        if os.path.exists(img_path):
            st.image(img_path, caption=f"{selected_row['Event_Type']} at {selected_row['Timestamp']}", use_container_width=True)
            st.info(f"Details: {selected_row['Details']} | Track ID: {selected_row['Track_ID']}")
        else:
            st.warning("Snapshot image not found. It may have been deleted.")

else:
    st.info("No events logged yet. Start the main.py processing script to see data here.")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Alerts", 0)
    col2.metric("Intrusions", 0)
    col3.metric("Loitering", 0)
    col4.metric("Overcrowding", 0)
    col5.metric("Violence🚨", 0)
