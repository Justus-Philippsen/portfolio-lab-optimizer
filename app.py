from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="PortfolioLab",
    page_icon="PL",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=3600, show_spinner=False)
def download_market_data(tickers: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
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
        last_price = float(close_prices[ticker].dropna().iloc[-1])
        currency = "N/A"

        try:
            currency = yf.Ticker(ticker).fast_info.get("currency", "N/A")
        except Exception:
            pass

        metadata_rows.append(
            {
                "ticker": ticker,
                "last_price": last_price,
                "currency": currency,
            }
        )

    return close_prices, pd.DataFrame(metadata_rows)


def clean_tickers(raw_tickers: str) -> list[str]:
    values = raw_tickers.replace("\n", ",").replace(";", ",").split(",")
    return list(dict.fromkeys(value.strip().upper() for value in values if value.strip()))


def validate_import(uploaded_file) -> pd.DataFrame:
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

def calculate_portfolio_risk(
    prices: pd.DataFrame, portfolio: pd.DataFrame
) -> tuple[dict, pd.Series]:
    available = [ticker for ticker in portfolio["ticker"] if ticker in prices.columns]
    aligned_prices = prices[available].ffill().dropna()

    weights = portfolio.set_index("ticker").loc[available, "weight"].astype(float)
    weights = weights / weights.sum()

    daily_returns = aligned_prices.pct_change(fill_method=None).dropna()
    portfolio_returns = daily_returns.mul(weights, axis=1).sum(axis=1)

    annual_return = (1 + portfolio_returns).prod() ** (252 / len(portfolio_returns)) - 1
    annual_volatility = portfolio_returns.std() * np.sqrt(252)
    sharpe_ratio = (
        (annual_return - 0.02) / annual_volatility
        if annual_volatility > 0
        else np.nan
    )

    cumulative = (1 + portfolio_returns).cumprod()
    drawdown = cumulative / cumulative.cummax() - 1

    metrics = {
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": drawdown.min(),
        "observations": len(portfolio_returns),
    }
    return metrics, portfolio_returns

def simulate_portfolios(
    prices: pd.DataFrame, portfolio: pd.DataFrame, simulations: int = 5000
) -> tuple[pd.DataFrame, list[str]]:
    available = [ticker for ticker in portfolio["ticker"] if ticker in prices.columns]
    asset_prices = prices[available].ffill().dropna()
    returns = asset_prices.pct_change(fill_method=None).dropna()

    annual_returns = returns.mean() * 252
    annual_covariance = returns.cov() * 252

    rng = np.random.default_rng(42)
    weights = rng.dirichlet(np.ones(len(available)), size=simulations)

    expected_returns = weights @ annual_returns.values
    expected_volatility = np.sqrt(
        np.einsum("ij,jk,ik->i", weights, annual_covariance.values, weights)
    )
    sharpe_ratios = np.divide(
        expected_returns - 0.02,
        expected_volatility,
        out=np.full(simulations, np.nan),
        where=expected_volatility > 0,
    )

    simulation_data = pd.DataFrame(
        {
            "expected_return": expected_returns,
            "expected_volatility": expected_volatility,
            "sharpe_ratio": sharpe_ratios,
        }
    )

    for index, ticker in enumerate(available):
        simulation_data[ticker] = weights[:, index]

    return simulation_data, available

def build_rebalancing_plan(
    portfolio: pd.DataFrame, target_weights: pd.Series
) -> pd.DataFrame:
    plan = portfolio[["ticker", "quantity", "last_price", "market_value", "weight"]].copy()
    total_value = plan["market_value"].sum()

    plan["target_weight"] = plan["ticker"].map(target_weights).fillna(0.0)
    plan["target_value"] = total_value * plan["target_weight"]
    plan["trade_value"] = plan["target_value"] - plan["market_value"]
    plan["trade_quantity"] = plan["trade_value"] / plan["last_price"]

    plan["action"] = np.where(
        plan["trade_value"] > 1,
        "Buy",
        np.where(plan["trade_value"] < -1, "Sell", "Hold"),
    )

    return plan.sort_values("trade_value", ascending=False).reset_index(drop=True)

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
            background-color: #1e293b;
            border: 1px solid #334155;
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
            placeholder="Example: VWCE.DE, MSFT, ASML, IGLN.L",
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
                st.dataframe(
                    imported_positions,
                    hide_index=True,
                    use_container_width=True,
                )

                if st.button(
                    "Use imported portfolio",
                    type="primary",
                    key="import_button",
                ):
                    save_portfolio(
                        imported_positions,
                        f"Import: {uploaded_file.name}",
                    )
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
                    "ticker": ["VWCE.DE", "MSFT", "ASML", "IGLN.L"],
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
                st.warning("No usable data was found for: " + ", ".join(missing_tickers))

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

elif page == "Risk Dashboard":
    if "portfolio_table" not in st.session_state or "price_history" not in st.session_state:
        st.warning("Load a portfolio in Portfolio Setup first.")
    else:
        portfolio = st.session_state["portfolio_table"]
        prices = st.session_state["price_history"]

        try:
            metrics, portfolio_returns = calculate_portfolio_risk(prices, portfolio)
        except Exception as error:
            st.error(f"Risk calculation failed: {error}")
            st.stop()

        st.markdown(
            '<p class="subtitle">Historical performance and risk based on adjusted daily closing prices.</p>',
            unsafe_allow_html=True,
        )

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Annualized return", f'{metrics["annual_return"]:.2%}')
        col2.metric("Annualized volatility", f'{metrics["annual_volatility"]:.2%}')
        col3.metric("Sharpe ratio", f'{metrics["sharpe_ratio"]:.2f}')
        col4.metric("Maximum drawdown", f'{metrics["max_drawdown"]:.2%}')
        col5.metric("Trading days", f'{metrics["observations"]:,}')

        cumulative = (1 + portfolio_returns).cumprod()
        equity_chart = go.Figure()
        equity_chart.add_trace(
            go.Scatter(
                x=cumulative.index,
                y=cumulative.values,
                mode="lines",
                line=dict(color="#2563eb", width=2.5),
                name="Portfolio",
            )
        )
        equity_chart.update_layout(
            title="Growth of 1.00",
            template="plotly_white",
            height=430,
            margin=dict(l=20, r=20, t=55, b=20),
            yaxis_title="Portfolio value",
            xaxis_title=None,
            showlegend=False,
        )
        st.plotly_chart(equity_chart, use_container_width=True)

        st.caption(
            "Metrics are historical estimates using 252 trading days and a 2% annual "
            "risk-free rate. Past performance is not indicative of future results."
        )

elif page == "Optimizer":
    if "portfolio_table" not in st.session_state or "price_history" not in st.session_state:
        st.warning("Load a portfolio in Portfolio Setup first.")
    else:
        portfolio = st.session_state["portfolio_table"]
        prices = st.session_state["price_history"]

        try:
            simulations, tickers = simulate_portfolios(prices, portfolio)
        except Exception as error:
            st.error(f"Optimizer could not run: {error}")
            st.stop()

        max_sharpe_index = simulations["sharpe_ratio"].idxmax()
        min_volatility_index = simulations["expected_volatility"].idxmin()

        max_sharpe = simulations.loc[max_sharpe_index]
        min_volatility = simulations.loc[min_volatility_index]

        st.markdown(
            '<p class="subtitle">Long-only Monte Carlo portfolio simulation using historical daily returns.</p>',
            unsafe_allow_html=True,
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Simulations", f"{len(simulations):,}")
        col2.metric("Best Sharpe ratio", f'{max_sharpe["sharpe_ratio"]:.2f}')
        col3.metric("Max-Sharpe return", f'{max_sharpe["expected_return"]:.2%}')
        col4.metric("Min-volatility", f'{min_volatility["expected_volatility"]:.2%}')

        frontier_chart = px.scatter(
            simulations,
            x="expected_volatility",
            y="expected_return",
            color="sharpe_ratio",
            color_continuous_scale="Viridis",
            labels={
                "expected_volatility": "Expected annual volatility",
                "expected_return": "Expected annual return",
                "sharpe_ratio": "Sharpe ratio",
            },
            title="Simulated efficient frontier",
            template="plotly_dark",
        )
        frontier_chart.update_traces(marker=dict(size=5, opacity=0.65))
        frontier_chart.add_trace(
            go.Scatter(
                x=[max_sharpe["expected_volatility"]],
                y=[max_sharpe["expected_return"]],
                mode="markers",
                marker=dict(color="#facc15", size=14, symbol="star"),
                name="Maximum Sharpe",
            )
        )
        frontier_chart.add_trace(
            go.Scatter(
                x=[min_volatility["expected_volatility"]],
                y=[min_volatility["expected_return"]],
                mode="markers",
                marker=dict(color="#38bdf8", size=12, symbol="diamond"),
                name="Minimum volatility",
            )
        )
        frontier_chart.update_layout(
            height=500,
            margin=dict(l=20, r=20, t=55, b=20),
            xaxis_tickformat=".0%",
            yaxis_tickformat=".0%",
        )
        st.plotly_chart(frontier_chart, use_container_width=True)

        allocation_left, allocation_right = st.columns(2)

        with allocation_left:
            st.subheader("Maximum-Sharpe allocation")
            max_sharpe_table = pd.DataFrame(
                {
                    "Ticker": tickers,
                    "Weight": [max_sharpe[ticker] for ticker in tickers],
                }
            )
            max_sharpe_table["Weight"] = max_sharpe_table["Weight"].map(
                lambda value: f"{value:.2%}"
            )
            st.dataframe(max_sharpe_table, hide_index=True, use_container_width=True)

        with allocation_right:
            st.subheader("Minimum-volatility allocation")
            min_volatility_table = pd.DataFrame(
                {
                    "Ticker": tickers,
                    "Weight": [min_volatility[ticker] for ticker in tickers],
                }
            )
            min_volatility_table["Weight"] = min_volatility_table["Weight"].map(
                lambda value: f"{value:.2%}"
            )
            st.dataframe(min_volatility_table, hide_index=True, use_container_width=True)

        export_data = pd.DataFrame(
            {
                "Ticker": tickers,
                "Maximum Sharpe Weight": [
                    max_sharpe[ticker] for ticker in tickers
                ],
                "Minimum Volatility Weight": [
                    min_volatility[ticker] for ticker in tickers
                ],
            }
        )

        st.download_button(
            "Download optimizer allocations (CSV)",
            data=export_data.to_csv(index=False).encode("utf-8"),
            file_name="portfoliolab_optimizer_allocations.csv",
            mime="text/csv",
        )

        st.caption(
            "Simulations use historical annualized returns and covariance with a 2% "
            "risk-free rate. Results are illustrative only and are not investment advice."
        )

elif page == "Rebalancing":
    if "portfolio_table" not in st.session_state or "price_history" not in st.session_state:
        st.warning("Load a portfolio in Portfolio Setup first.")
    else:
        portfolio = st.session_state["portfolio_table"]
        prices = st.session_state["price_history"]

        try:
            simulations, tickers = simulate_portfolios(prices, portfolio)
            max_sharpe = simulations.loc[simulations["sharpe_ratio"].idxmax()]
            target_weights = pd.Series(
                {ticker: max_sharpe[ticker] for ticker in tickers}
            )
            plan = build_rebalancing_plan(portfolio, target_weights)
        except Exception as error:
            st.error(f"Rebalancing plan could not be calculated: {error}")
            st.stop()

        st.markdown(
            '<p class="subtitle">Compare current portfolio weights with the simulated maximum-Sharpe allocation.</p>',
            unsafe_allow_html=True,
        )

        buy_value = plan.loc[plan["trade_value"] > 0, "trade_value"].sum()
        sell_value = abs(plan.loc[plan["trade_value"] < 0, "trade_value"].sum())
        turnover = plan["trade_value"].abs().sum() / plan["market_value"].sum()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Positions", f"{len(plan)}")
        col2.metric("Estimated purchases", f"{buy_value:,.2f}")
        col3.metric("Estimated sales", f"{sell_value:,.2f}")
        col4.metric("Portfolio turnover", f"{turnover:.2%}")

        display_plan = plan.copy()
        display_plan["last_price"] = display_plan["last_price"].map(
            lambda value: f"{value:,.2f}"
        )
        display_plan["market_value"] = display_plan["market_value"].map(
            lambda value: f"{value:,.2f}"
        )
        display_plan["weight"] = display_plan["weight"].map(
            lambda value: f"{value:.2%}"
        )
        display_plan["target_weight"] = display_plan["target_weight"].map(
            lambda value: f"{value:.2%}"
        )
        display_plan["target_value"] = display_plan["target_value"].map(
            lambda value: f"{value:,.2f}"
        )
        display_plan["trade_value"] = display_plan["trade_value"].map(
            lambda value: f"{value:,.2f}"
        )
        display_plan["trade_quantity"] = display_plan["trade_quantity"].map(
            lambda value: f"{value:,.2f}"
        )

        display_plan = display_plan.rename(
            columns={
                "ticker": "Ticker",
                "quantity": "Current quantity",
                "last_price": "Last price",
                "market_value": "Current value",
                "weight": "Current weight",
                "target_weight": "Target weight",
                "target_value": "Target value",
                "trade_value": "Trade value",
                "trade_quantity": "Trade quantity",
                "action": "Action",
            }
        )

        st.subheader("Suggested trades")
        st.dataframe(display_plan, hide_index=True, use_container_width=True)

        st.caption(
            "Suggested trades use the simulated maximum-Sharpe allocation and latest "
            "available adjusted closing prices. Taxes, spreads, broker fees, minimum "
            "order sizes and fractional-share restrictions are not included."
        )

elif page == "Backtest & Report":
    if "portfolio_table" not in st.session_state or "price_history" not in st.session_state:
        st.warning("Load a portfolio in Portfolio Setup first.")
    else:
        portfolio = st.session_state["portfolio_table"]
        prices = st.session_state["price_history"]

        available = [
            ticker for ticker in portfolio["ticker"] if ticker in prices.columns
        ]
        aligned_prices = prices[available].ffill().dropna()
        asset_returns = aligned_prices.pct_change(fill_method=None).dropna()

        current_weights = (
            portfolio.set_index("ticker")
            .loc[available, "weight"]
            .astype(float)
        )
        current_weights = current_weights / current_weights.sum()

        equal_weights = pd.Series(
            np.ones(len(available)) / len(available),
            index=available,
        )

        portfolio_returns = asset_returns.mul(current_weights, axis=1).sum(axis=1)
        equal_weight_returns = asset_returns.mul(equal_weights, axis=1).sum(axis=1)

        portfolio_growth = (1 + portfolio_returns).cumprod()
        equal_growth = (1 + equal_weight_returns).cumprod()

        portfolio_drawdown = portfolio_growth / portfolio_growth.cummax() - 1
        equal_drawdown = equal_growth / equal_growth.cummax() - 1

        def annualized_return(returns: pd.Series) -> float:
            return (1 + returns).prod() ** (252 / len(returns)) - 1

        def annualized_volatility(returns: pd.Series) -> float:
            return returns.std() * np.sqrt(252)

        st.markdown(
            '<p class="subtitle">Historical comparison of your current market-value allocation and an equal-weight reference portfolio.</p>',
            unsafe_allow_html=True,
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric(
            "Portfolio return",
            f"{annualized_return(portfolio_returns):.2%}",
        )
        col2.metric(
            "Equal-weight return",
            f"{annualized_return(equal_weight_returns):.2%}",
        )
        col3.metric(
            "Portfolio volatility",
            f"{annualized_volatility(portfolio_returns):.2%}",
        )
        col4.metric(
            "Portfolio max drawdown",
            f"{portfolio_drawdown.min():.2%}",
        )

        backtest_chart = go.Figure()
        backtest_chart.add_trace(
            go.Scatter(
                x=portfolio_growth.index,
                y=portfolio_growth.values,
                mode="lines",
                name="Current allocation",
                line=dict(color="#2563eb", width=2.5),
            )
        )
        backtest_chart.add_trace(
            go.Scatter(
                x=equal_growth.index,
                y=equal_growth.values,
                mode="lines",
                name="Equal-weight reference",
                line=dict(color="#94a3b8", width=2, dash="dash"),
            )
        )
        backtest_chart.update_layout(
            title="Historical growth comparison",
            template="plotly_dark",
            height=460,
            margin=dict(l=20, r=20, t=55, b=20),
            yaxis_title="Growth of 1.00",
            xaxis_title=None,
            legend_title=None,
        )
        st.plotly_chart(backtest_chart, use_container_width=True)

        report_table = pd.DataFrame(
            {
                "Metric": [
                    "Annualized return",
                    "Annualized volatility",
                    "Maximum drawdown",
                ],
                "Current allocation": [
                    annualized_return(portfolio_returns),
                    annualized_volatility(portfolio_returns),
                    portfolio_drawdown.min(),
                ],
                "Equal-weight reference": [
                    annualized_return(equal_weight_returns),
                    annualized_volatility(equal_weight_returns),
                    equal_drawdown.min(),
                ],
            }
        )

        display_report = report_table.copy()
        display_report["Current allocation"] = display_report[
            "Current allocation"
        ].map(lambda value: f"{value:.2%}")
        display_report["Equal-weight reference"] = display_report[
            "Equal-weight reference"
        ].map(lambda value: f"{value:.2%}")

        st.subheader("Backtest summary")
        st.dataframe(display_report, hide_index=True, use_container_width=True)

        st.download_button(
            "Download backtest summary (CSV)",
            data=report_table.to_csv(index=False).encode("utf-8"),
            file_name="portfoliolab_backtest_summary.csv",
            mime="text/csv",
        )

        st.caption(
            "This is a historical, static-weight comparison using adjusted daily "
            "closing prices. It excludes trading costs, taxes, rebalancing frequency "
            "and future changes in the portfolio."
        )

else:
    if st.session_state.get("portfolio_ready", False):
        st.info("Portfolio input is ready.")
    else:
        st.warning("Start in Portfolio Setup by entering tickers or importing a portfolio.")