import pandas as pd
import streamlit as st
from groq import Groq

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Brightcart Weekly Sales",
    layout="wide"
)

st.title("Brightcart Weekly Sales Dashboard")


# ==========================================
# 2. LOAD AND CLEAN DATA
# ==========================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        "clean_Data.csv",
        parse_dates=["date"]
    )

    # FIX 1: Convert sales column to numeric
    # Handles values such as "$1,200.50" and "1200.50"
    df["sales"] = (
        df["sales"]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    df["sales"] = pd.to_numeric(
        df["sales"],
        errors="coerce"
    )

    # FIX 2: Handle invalid sales values
    invalid_sales = df["sales"].isna().sum()

    if invalid_sales > 0:
        st.warning(
            f"{invalid_sales} rows contain missing or invalid "
            "sales values. These rows will be excluded."
        )

    df = df.dropna(subset=["sales", "date"]).copy()

    # FIX 3: Calculate the start of each week (Monday)
    df["week"] = (
        df["date"]
        - pd.to_timedelta(df["date"].dt.weekday, unit="D")
    )

    return df


try:
    df = load_data()

except FileNotFoundError:
    st.error(
        "File 'clean_Data.csv' was not found. "
        "Place it in the same folder as app.py."
    )
    st.stop()

except (ValueError, KeyError) as error:
    st.error(f"Error loading dataset: {error}")
    st.stop()


# ==========================================
# 3. SIDEBAR STORE FILTER
# ==========================================

st.sidebar.header("Dashboard Filters")

stores = st.sidebar.multiselect(
    "Select Stores",
    options=sorted(df["store"].dropna().unique().tolist()),
    default=sorted(df["store"].dropna().unique().tolist())
)

filtered_df = df[df["store"].isin(stores)].copy()


# ==========================================
# 4. TOTAL SALES METRIC
# ==========================================

# FIX 4: Sales column is now numeric
total_sales = filtered_df["sales"].sum()

st.metric(
    label="Total Sales",
    value=f"{total_sales:,.0f}"
)


# ==========================================
# 5. WEEKLY SALES BY STORE
# ==========================================

st.subheader("Weekly Sales by Store")

weekly = (
    filtered_df.groupby(["week", "store"])["sales"]
    .sum()
    .reset_index()
)

if not weekly.empty:

    weekly_pivot = weekly.pivot(
        index="week",
        columns="store",
        values="sales"
    )

    st.line_chart(weekly_pivot)

else:
    st.info("No sales data available for the selected stores.")


# ==========================================
# 6. TOP CATEGORIES
# ==========================================

st.subheader("Top Categories")

top = (
    filtered_df.groupby("category")["sales"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

st.dataframe(
    top,
    use_container_width=True,
    hide_index=True
)


# ==========================================
# 7. AI SALES ASSISTANT
# ==========================================

st.divider()

st.subheader("Ask a Question About Your Sales")

question = st.text_input(
    "Example: Which store sold the most in the week of Oct 12?"
)

if question.strip():

    if filtered_df.empty:
        st.warning("Please select at least one store.")

    else:

        data_summary = (
            filtered_df.groupby(
                ["week", "store", "category"]
            )["sales"]
            .sum()
            .reset_index()
            .to_csv(index=False)
        )

        try:

            # FIX: Use Groq client directly
            client = Groq(
                api_key=st.secrets["GROQ_API_KEY"]
            )

            with st.spinner("Analyzing sales data..."):

                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a sales analyst for Brightcart. "
                                "Answer questions using only the provided "
                                "sales data. If information is unavailable, "
                                "say you don't have that information."
                            )
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Sales Data:\n{data_summary}\n\n"
                                f"Question: {question}"
                            )
                        }
                    ],
                    max_tokens=1500
                )

            st.success("Analysis Complete")

            st.write(
                response.choices[0].message.content
            )

        except Exception as error:

            st.error(f"AI Assistant Error: {error}")

            # Show full traceback for debugging
            st.exception(error)
