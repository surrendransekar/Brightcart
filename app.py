import pandas as pd
import streamlit as st
from openai import OpenAI

# ---------------------------------------
# Page Configuration
# ---------------------------------------

st.set_page_config(
    page_title="Brightcart Weekly Sales",
    layout="wide"
)

st.title("Brightcart Weekly Sales Dashboard")

# ---------------------------------------
# Load Dataset
# ---------------------------------------

df = pd.read_csv(
    "clean_Data.csv",
    parse_dates=["date"]
)

# Calculate the starting date of each week (Monday)
df["week"] = df["date"] - pd.to_timedelta(
    df["date"].dt.weekday,
    unit="D"
)

# ---------------------------------------
# Sidebar Store Filter
# ---------------------------------------

stores = st.sidebar.multiselect(
    "Select stores",
    df["store"].unique(),
    default=list(df["store"].unique())
)

df = df[df["store"].isin(stores)]

# ---------------------------------------
# Total Sales Metric
# ---------------------------------------

st.metric(
    "Total Sales",
    f"{df['sales'].sum():,.0f}"
)

# ---------------------------------------
# Weekly Sales by Store
# ---------------------------------------

st.subheader("Weekly Sales by Store")

weekly = (
    df.groupby(["week", "store"])["sales"]
    .sum()
    .reset_index()
)

st.line_chart(
    weekly.pivot(
        index="week",
        columns="store",
        values="sales"
    )
)

# ---------------------------------------
# Top Categories
# ---------------------------------------

st.subheader("Top Categories")

top = (
    df.groupby("category")["sales"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

st.dataframe(
    top,
    use_container_width=True
)

# ---------------------------------------
# AI Sales Assistant
# ---------------------------------------

st.divider()

st.subheader("Ask a Question About Your Sales")

question = st.text_input(
    "Example: Which store sold the most in the week of Oct 12?"
)

if question:

    # Prepare sales data summary
    data_summary = (
        df.groupby(["week", "store", "category"])["sales"]
        .sum()
        .reset_index()
        .to_csv(index=False)
    )

    # Initialize Groq API client
    client = OpenAI(
        api_key=st.secrets["GROQ_API_KEY"],
        base_url="https://api.groq.com/openai/v1"
    )

    # Generate AI response
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        max_tokens=1500,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a sales analyst for Brightcart. "
                    "Answer questions only using the sales data provided. "
                    "If the answer is not available in the data, "
                    "say you don't have that information. "
                    "Keep answers short and accurate."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Sales data (CSV):\n{data_summary}\n\n"
                    f"Question: {question}"
                )
            }
        ]
    )

    # Display AI response
    st.write(response.choices[0].message.content)
