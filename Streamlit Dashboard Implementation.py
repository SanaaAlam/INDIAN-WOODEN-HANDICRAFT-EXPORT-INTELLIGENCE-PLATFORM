import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Indian Wooden Handicraft Intelligence", layout="wide"
)

st.title("🪵 Indian Wooden Handicraft Export Intelligence Platform")
st.markdown(
    "Predict export consignment values, evaluate delay risks, and analyze regional trade hubs."
)

st.sidebar.header("Filter Shipments")
hub = st.sidebar.selectbox(
    "Craft Hub", ["Saharanpur", "Jodhpur", "Channapatna", "Kashmir", "Kerala"]
)
wood = st.sidebar.selectbox(
    "Wood Type", ["Sheesham", "Teak", "Mango Wood", "Rosewood", "Pine"]
)
category = st.sidebar.selectbox(
    "Category", ["Wall Decor", "Furniture", "Sculptures", "Kitchenware", "Toys"]
)

st.subheader("Key Export Metrics")
col1, col2, col3 = st.columns(3)
col1.metric("Selected Hub", hub)
col2.metric("Primary Wood Material", wood)
col3.metric("Trade Route", "India ➡️ Global")

st.info(
    "Run the local Streamlit application using: `streamlit run app.py` after saving model weights."
)