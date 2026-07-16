from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


st.set_page_config(
    page_title="PortfolioLab",
    page_icon="PL",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=3600, show_spinner=False)
def download_market_data(tickers: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download adjusted daily prices and basic instrument metadata."""
    prices = yf.download(
        list(tickers),
        period="5y",
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )

    if prices.empty:
        return pd.DataFrame(), pd.DataFrame()

    if isinstance(prices.columns, pd.MultiIndex):
        close_prices = prices["Close"].copy()
    else:
        close_prices = prices[["Close"]].copy()
        close_prices.columns = list(tickers)

    if isinstance(close_prices, pd.Series):
        close_prices = close_prices.to_frame(name=tickers[0])

    close_prices = close_prices.dropna(axis=1, how="all").ffill().dropna(how="all")

    metadata_rows = []
    for ticker in close_prices.columns:
        try:
            info = yf.Ticker(ticker).fast_info
            metadata_rows.append(
                {
                    "ticker": ticker,
                    "last_price": float(close_prices[ticker].dropna().iloc[-1]),
                    "currency": info.get("currency", "N/A"),
                }
            )
        except Exception:
            metadata_rows.append(
                {
                    "ticker": ticker,
                    "last_price": float(close_prices[ticker].dropna().iloc[-1]),
                    "currency": "N/A",
                }
            )

    return close_prices, pd.DataFrame(metadata_rows)


def clean_tickers(raw_tickers: str) -> list[str]:
    values = raw_tickers.replace("\n", ",").replace(";", ",").split(",")
    return list(dict.fromkeys(value.strip().upper() for value in values if value.strip()))


def validate_import(uploaded_file) -> pd.DataFrame:
    """Read a portfolio CSV/XLSX and return ticker and quantity columns."""
    if uploaded_file.name.lower().endswith(".csv"):
        raw = pd.read_csv(uploaded_file)
    else:
        raw = pd.read_excel(BytesIO(uploaded_file.getvalue()))

    raw.columns = [str(column).strip().lower().replace(" ", "_") for column in raw.columns]

    if "ticker" not in raw.columns:
        raise ValueError("The uploaded file must contain a 'ticker' column.")

    if "quantity" not in raw.columns:
        raise ValueError("The uploaded file must contain a 'quantity' column.")

    portfolio = raw[["ticker", "quantity"]].copy()
    portfolio["ticker"] = portfolio["ticker"].astype(str).str.strip().str.upper()
    portfolio["quantity"] = pd.to_numeric(portfolio["quantity"], errors="coerce")
    portfolio = portfolio.dropna(subset=["ticker", "quantity"])
    portfolio = portfolio[(portfolio["ticker"] != "") & (portfolio["quantity"] > 0)]
    portfolio = portfolio.groupby("ticker", as_index=False)["quantity"].sum()

    if portfolio.empty:
        raise ValueError("No valid positive positions were found in the uploaded file.")

    return portfolio


def build_portfolio_table(
    positions: pd.DataFrame, metadata: pd.DataFrame
) -> pd.DataFrame:
    result = positions.merge(metadata, on="ticker", how="left")
    result = result.dropna(subset=["last_price"]).copy()
    result["market_value"] = result["quantity"] * result["last_price"]
    total_value = result["market_value"].sum()
    result["weight"] = np.where(total_value > 0, result["market_value"] / total_value, 0.0)
    return result.sort_values("market_value", ascending=False).reset_index(drop=True)


def save_portfolio(positions: pd.DataFrame, source: str) -> None:
    st.session_state["positions"] = positions
    st.session_state["portfolio_source"] = source
    st.session_state["portfolio_ready"] = True


st.markdown(
    """
    <style>
        .block-container {
            max-width: 1400px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        h1 {
            margin-bottom: 0.2rem;
        }
        .subtitle {
            color: #64748b;
            font-size: 1.05rem;
            margin-bottom: 1.5rem;
        }
        div[data-testid="stMetric"] {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## PortfolioLab")
    st.caption("Portfolio construction & risk analytics")
    st.divider()

    page = st.radio(
        "Navigation",
        ["Portfolio Setup", "Risk Dashboard", "Optimizer", "Rebalancing", "Backtest & Report"],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption("Market data: Yahoo Finance")
    st.caption("For research and education only")

st.title(page)

if page == "Portfolio Setup":
    st.markdown(
        '<p class="subtitle">Enter securities or import your existing portfolio. '
        "PortfolioLab retrieves market prices and calculates market-value weights automatically.</p>",
        unsafe_allow_html=True,
    )

    tab_manual, tab_import, tab_demo = st.tabs(
        ["Enter tickers", "Import portfolio", "Load demo"]
    )

    with tab_manual:
        st.subheader("Build a portfolio")
        tickers_raw = st.text_area(
            "Tickers",
            placeholder="Example: VWCE, MSFT, ASML, IGLN",
            help="Separate tickers with commas. If quantities are unknown, PortfolioLab starts with equal weights.",
        )

        if st.button("Analyze tickers", type="primary", key="manual_button"):
            tickers = clean_tickers(tickers_raw)

            if not tickers:
                st.error("Please enter at least one valid ticker.")
            else:
                positions = pd.DataFrame(
                    {
                        "ticker": tickers,
                        "quantity": np.ones(len(tickers)),
                    }
                )
                save_portfolio(positions, "Manual ticker entry")
                st.rerun()

    with tab_import:
        st.subheader("Import an existing portfolio")
        st.write(
            "Upload a broker export or create a file with at least two columns: "
            "`ticker` and `quantity`."
        )
        uploaded_file = st.file_uploader(
            "Upload a CSV or Excel file",
            type=["csv", "xlsx"],
            help="Example: ticker, quantity. An average_cost column is optional and not required.",
        )

        template = pd.DataFrame(
            {
                "ticker": ["VWCE.DE", "MSFT", "ASML"],
                "quantity": [18, 6, 2],
                "average_cost": [124.50, 398.20, 710.00],
            }
        )
        st.download_button(
            "Download CSV template",
            data=template.to_csv(index=False).encode("utf-8"),
            file_name="portfoliolab_template.csv",
            mime="text/csv",
        )

        if uploaded_file is not None:
            try:
                imported_positions = validate_import(uploaded_file)
                st.success(f"Validated {len(imported_positions)} position(s).")
                st.dataframe(imported_positions, hide_index=True, use_container_width=True)

                if st.button("Use imported portfolio", type="primary", key="import_button"):
                    save_portfolio(imported_positions, f"Import: {uploaded_file.name}")
                    st.rerun()

            except Exception as error:
                st.error(f"Import error: {error}")

    with tab_demo:
        st.subheader("Explore a demo portfolio")
        st.write(
            "Load a diversified ETF and equity portfolio to explore the complete workflow."
        )

        if st.button("Load demo portfolio", key="demo_button"):
            demo_positions = pd.DataFrame(
                {
                    "ticker": ["VWCE.DE", "MSFT", "ASML", "IGLN.DE"],
                    "quantity": [20, 8, 3, 12],
                }
            )
            save_portfolio(demo_positions, "PortfolioLab demo portfolio")
            st.rerun()

    if st.session_state.get("portfolio_ready", False):
        st.divider()
        st.subheader("Current portfolio")

        positions = st.session_state["positions"]
        tickers = tuple(positions["ticker"].tolist())

        with st.spinner("Retrieving market data and calculating portfolio weights..."):
            prices, metadata = download_market_data(tickers)

        if prices.empty or metadata.empty:
            st.error(
                "No market data could be retrieved. Check ticker symbols and try again."
            )
        else:
            portfolio = build_portfolio_table(positions, metadata)

            missing_tickers = sorted(set(tickers) - set(portfolio["ticker"]))
            if missing_tickers:
                st.warning(
                    "No usable data was found for: " + ", ".join(missing_tickers)
                )

            if portfolio.empty:
                st.error("No valid positions remain after market-data validation.")
            else:
                total_value = portfolio["market_value"].sum()
                latest_date = prices.index.max().strftime("%d %b %Y")

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Portfolio market value", f"{total_value:,.2f}")
                col2.metric("Positions", f"{len(portfolio)}")
                col3.metric("Data through", latest_date)
                col4.metric("Input source", st.session_state["portfolio_source"])

                display = portfolio.copy()
                display["last_price"] = display["last_price"].map(lambda value: f"{value:,.2f}")
                display["market_value"] = display["market_value"].map(lambda value: f"{value:,.2f}")
                display["weight"] = display["weight"].map(lambda value: f"{value:.2%}")
                display = display.rename(
                    columns={
                        "ticker": "Ticker",
                        "quantity": "Quantity",
                        "last_price": "Last price",
                        "currency": "Currency",
                        "market_value": "Market value",
                        "weight": "Weight",
                    }
                )

                st.dataframe(display, hide_index=True, use_container_width=True)
                st.caption(
                    "Market values use the latest available adjusted close price. "
                    "Data may be delayed and can differ from broker quotes."
                )

                st.session_state["portfolio_table"] = portfolio
                st.session_state["price_history"] = prices

else:
    if st.session_state.get("portfolio_ready", False):
        st.info(
            "Portfolio input is ready. Risk analytics, optimization and rebalancing "
            "will be activated in the next modules."
        )
    else:
        st.warning("Start in Portfolio Setup by entering tickers or importing a portfolio.")