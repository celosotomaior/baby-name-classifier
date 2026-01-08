"""
Streamlit UI for Baby Name Classifier.

Provides interactive interface for:
- Single name prediction
- Batch prediction (multi-line input or CSV upload)
- Connection testing
- Debug mode
"""

import streamlit as st
import requests
import pandas as pd
import io
from typing import Optional
import os

# Page configuration
st.set_page_config(
    page_title="Baby Name Classifier",
    page_icon="👶",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
def get_api_url() -> str:
    """Get API base URL from env or sidebar."""
    default_url = os.getenv("API_BASE_URL", "http://localhost:8000")
    
    if "api_url" not in st.session_state:
        st.session_state.api_url = default_url
    
    return st.session_state.api_url


def test_connection(api_url: str) -> dict:
    """
    Test connection to API health endpoint.
    
    Returns:
        Health check response dict or None on error
    """
    try:
        response = requests.get(f"{api_url}/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "Connection refused. Is the backend running?"}
    except requests.exceptions.Timeout:
        return {"error": "Connection timeout"}
    except Exception as e:
        return {"error": str(e)}


def predict_single(api_url: str, name: str) -> Optional[dict]:
    """
    Predict gender for a single name.
    
    Returns:
        Prediction result dict or None on error
    """
    try:
        response = requests.post(
            f"{api_url}/predict",
            json={"name": name},
            timeout=10
        )
        response.raise_for_status()
        return response.json()["result"]
    except requests.exceptions.RequestException as e:
        st.error(f"❌ API Error: {e}")
        return None
    except Exception as e:
        st.error(f"❌ Unexpected error: {e}")
        return None


def predict_batch(api_url: str, names: list) -> Optional[dict]:
    """
    Predict gender for multiple names.
    
    Returns:
        Batch prediction response or None on error
    """
    try:
        response = requests.post(
            f"{api_url}/predict/batch",
            json={"names": names},
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"❌ API Error: {e}")
        return None
    except Exception as e:
        st.error(f"❌ Unexpected error: {e}")
        return None


# Initialize session state
get_api_url()

# Sidebar
with st.sidebar:
    st.title("👶 Baby Name Classifier")
    st.markdown("---")
    
    # API Configuration
    with st.expander("⚙️ API Settings", expanded=False):
        api_url_input = st.text_input(
            "API Base URL",
            value=st.session_state.api_url,
            help="Backend API endpoint URL"
        )
        
        if api_url_input != st.session_state.api_url:
            st.session_state.api_url = api_url_input
            st.rerun()
        
        if st.button("🔍 Test Connection", use_container_width=True):
            with st.spinner("Testing..."):
                health = test_connection(get_api_url())
                
                if "error" in health:
                    st.error(f"❌ {health['error']}")
                elif health.get("model_loaded"):
                    st.success("✅ Connected! Model is ready.")
                    if "model_info" in health:
                        st.json(health["model_info"])
                else:
                    st.warning("⚠️ Connected but model not loaded")
    
    st.markdown("---")
    
    # Display Options
    st.subheader("🎨 Display Options")
    show_debug = st.checkbox("Show debug info", value=False)
    confidence_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="Highlight predictions above this confidence"
    )
    
    st.markdown("---")
    
    # Info
    st.info(
        "**How it works:**\n\n"
        "This Naive Bayes classifier uses hashed character features "
        "(prefixes and suffixes) to predict whether a name is more likely "
        "to be given to a boy or girl based on training data."
    )


# Main App
st.title("👶 Baby Name Gender Classifier")
st.markdown("Predict whether a baby name is more likely to be a **Boy** or **Girl** name using machine learning.")

# Create tabs
tab1, tab2 = st.tabs(["🔍 Single Prediction", "📊 Batch Prediction"])

# Single Prediction Tab
with tab1:
    st.subheader("Predict Gender for a Single Name")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        name_input = st.text_input(
            "Enter a baby name",
            placeholder="e.g., Emily, John, Sophia...",
            help="Enter any name to classify"
        )
    
    with col2:
        st.write("")  # Spacing
        st.write("")  # Spacing
        predict_button = st.button("🔮 Predict", use_container_width=True, type="primary")
    
    if predict_button:
        if not name_input or not name_input.strip():
            st.warning("⚠️ Please enter a name")
        else:
            with st.spinner(f"Classifying '{name_input}'..."):
                result = predict_single(get_api_url(), name_input.strip())
            
            if result:
                # Display result
                label = result["label"]
                confidence = result["confidence"]
                
                # Color coding
                if label == "Boy":
                    emoji = "👦"
                    color = "blue"
                else:
                    emoji = "👧"
                    color = "pink"
                
                # Confidence badge
                if confidence >= confidence_threshold:
                    confidence_badge = f"🟢 High confidence ({confidence:.1%})"
                else:
                    confidence_badge = f"🟡 Low confidence ({confidence:.1%})"
                
                st.markdown(f"### {emoji} **{label}** {confidence_badge}")
                
                # Probability bars
                col_a, col_b = st.columns(2)
                
                with col_a:
                    st.metric(
                        "👧 Girl Probability",
                        f"{result['p_girl']:.1%}"
                    )
                    st.progress(result['p_girl'])
                
                with col_b:
                    st.metric(
                        "👦 Boy Probability",
                        f"{result['p_boy']:.1%}"
                    )
                    st.progress(result['p_boy'])
                
                # Debug info
                if show_debug:
                    with st.expander("🔧 Debug Information"):
                        st.json(result)

# Batch Prediction Tab
with tab2:
    st.subheader("Predict Gender for Multiple Names")
    
    # Input method selector
    input_method = st.radio(
        "Choose input method:",
        ["📝 Multi-line Text", "📄 CSV Upload"],
        horizontal=True
    )
    
    names_to_predict = []
    
    if input_method == "📝 Multi-line Text":
        names_text = st.text_area(
            "Enter names (one per line)",
            placeholder="Emily\nJohn\nSophia\nMichael\nOlivia",
            height=200
        )
        
        if names_text:
            names_to_predict = [name.strip() for name in names_text.split("\n") if name.strip()]
    
    else:  # CSV Upload
        uploaded_file = st.file_uploader(
            "Upload CSV file",
            type=["csv"],
            help="CSV should have a column with names (will use first column)"
        )
        
        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file)
                # Use first column
                names_to_predict = df.iloc[:, 0].astype(str).str.strip().tolist()
                st.success(f"✅ Loaded {len(names_to_predict)} names from CSV")
            except Exception as e:
                st.error(f"❌ Error reading CSV: {e}")
    
    # Predict button
    if st.button("🔮 Predict All", use_container_width=True, type="primary"):
        if not names_to_predict:
            st.warning("⚠️ No names to predict")
        else:
            with st.spinner(f"Classifying {len(names_to_predict)} names..."):
                batch_result = predict_batch(get_api_url(), names_to_predict)
            
            if batch_result:
                st.success(f"✅ Classified {batch_result['count']} names")
                
                # Create DataFrame
                df_results = pd.DataFrame(batch_result["results"])
                
                # Format for display
                df_display = df_results[["name", "label", "confidence", "p_girl", "p_boy"]].copy()
                df_display.columns = ["Name", "Predicted Gender", "Confidence", "P(Girl)", "P(Boy)"]
                
                # Format percentages
                df_display["Confidence"] = df_display["Confidence"].apply(lambda x: f"{x:.1%}")
                df_display["P(Girl)"] = df_display["P(Girl)"].apply(lambda x: f"{x:.1%}")
                df_display["P(Boy)"] = df_display["P(Boy)"].apply(lambda x: f"{x:.1%}")
                
                # Display with color coding
                def highlight_gender(row):
                    if row["Predicted Gender"] == "Boy":
                        return ['background-color: lightblue'] * len(row)
                    else:
                        return ['background-color: lightpink'] * len(row)
                
                st.dataframe(
                    df_display.style.apply(highlight_gender, axis=1),
                    use_container_width=True,
                    hide_index=True
                )
                
                # Download button
                csv = df_display.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name="baby_name_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
                # Summary statistics
                st.markdown("### 📊 Summary")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Names", batch_result["count"])
                
                with col2:
                    boy_count = sum(1 for r in batch_result["results"] if r["label"] == "Boy")
                    st.metric("👦 Boys", boy_count)
                
                with col3:
                    girl_count = sum(1 for r in batch_result["results"] if r["label"] == "Girl")
                    st.metric("👧 Girls", girl_count)
                
                # Debug
                if show_debug:
                    with st.expander("🔧 Full Debug Data"):
                        st.dataframe(df_results, use_container_width=True)


# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        <small>
            Baby Name Classifier v1.0 | Powered by Naive Bayes + FastAPI + Streamlit<br>
            Current API: <code>{}</code>
        </small>
    </div>
    """.format(get_api_url()),
    unsafe_allow_html=True
)
