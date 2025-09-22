import streamlit as st
import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt


def minimum_variance_portfolio(m, C):
    #Calculates the minimum variance portfolio.
    try:
        C_inv = np.linalg.inv(C)
        u = np.ones(len(m))
        weight_min_var = u @ C_inv / (u @ C_inv @ u.T)
        mu_min_var = weight_min_var @ m.T
        risk_min_var = math.sqrt(weight_min_var @ C @ weight_min_var.T)
        return risk_min_var, mu_min_var
    except np.linalg.LinAlgError:
        st.error("Could not calculate Minimum Variance Portfolio. The data might be highly correlated.")
        return None, None

def minimum_variance_line(m, C, mu):
    try:
        C_inv = np.linalg.inv(C)
        u = np.ones(len(m))
        p = np.array([[1, u @ C_inv @ m.T], [mu, m @ C_inv @ m.T]])
        q = np.array([[u @ C_inv @ u.T, 1], [m @ C_inv @ u.T, mu]])
        r = np.array([[u @ C_inv @ u.T, u @ C_inv @ m.T], [m @ C_inv @ u.T, m @ C_inv @ m.T]])
        
        w = (np.linalg.det(p) * (u @ C_inv) + np.linalg.det(q) * (m @ C_inv)) / np.linalg.det(r)
        var = math.sqrt(w @ C @ w.T)
        return w, var
    except np.linalg.LinAlgError:
        return np.zeros(len(m)), np.inf

def plot_efficient_frontier(m, C, risk_free_rate):
    fig, ax = plt.subplots(figsize=(10, 6))
    returns_curve = np.linspace(-3, 5, num=2000)
    risk_curve = [minimum_variance_line(m, C, mu)[1] for mu in returns_curve]
    
    risk_min_var, mu_min_var = minimum_variance_portfolio(m, C)

    if risk_min_var is not None:
        higher_returns = [r for r in returns_curve if r >= mu_min_var]
        higher_risk = [risk_curve[i] for i, r in enumerate(returns_curve) if r >= mu_min_var]
        
        u = np.ones(len(m))
        market_weights = (m - risk_free_rate * u) @ np.linalg.inv(C) / ((m - risk_free_rate * u) @ np.linalg.inv(C) @ u.T)
        mu_market = market_weights @ m.T
        risk_market = math.sqrt(market_weights @ C @ market_weights.T)

        ax.plot(higher_risk, higher_returns, color='mediumseagreen', label='Efficient Frontier')
        ax.plot(risk_curve, returns_curve, color='royalblue', label='Minimum Variance Curve')
        ax.set_xlabel("Risk (Annualized Std. Dev)")
        ax.set_ylabel("Returns (Annualized)")
        ax.set_title("Minimum Variance Curve & Efficient Frontier")
        ax.plot(risk_market, mu_market, 'o', color='orange', markersize=8, label='Optimal Portfolio')
        ax.plot(risk_min_var, mu_min_var, 'o', color='red', markersize=8, label='Min. Variance Portfolio')
        ax.legend()
        ax.grid(True)
        ax.set_ylim([-3, 5])
        return fig, mu_market, risk_market
    return None, None, None

def plot_capital_line(m, C, risk_free_rate, mu_market, risk_market):
    fig, ax = plt.subplots(figsize=(10, 6))
    returns_curve = np.linspace(-3, 5, num=2000)
    risk_curve = [minimum_variance_line(m, C, mu)[1] for mu in returns_curve]
    
    risk_cml = np.linspace(0, max(risk_curve) * 1.1 if risk_curve else 1, num=2000)
    returns_cml = [risk_free_rate + (mu_market - risk_free_rate) * i / risk_market for i in risk_cml]

    ax.plot(risk_curve, returns_curve, color='royalblue', label='Minimum Variance Curve')
    ax.plot(risk_cml, returns_cml, color='green', label='CML')
    ax.scatter(risk_market, mu_market, color='orange', label='Market Portfolio', marker='o', s=100, zorder=5)
    ax.set_xlabel("Risk (Annualized Std. Dev)")
    ax.set_ylabel("Returns (Annualized)")
    ax.set_title("Capital Market Line (CML)")
    ax.grid(True)
    ax.legend()
    ax.set_ylim([-3, 5])
    return fig

def plot_security_line(risk_free_rate, mu_market):
    fig, ax = plt.subplots(figsize=(10, 6))
    beta_k = np.linspace(-0.5, 2.5, 500)
    mu_k = risk_free_rate + (mu_market - risk_free_rate) * beta_k
    ax.plot(beta_k, mu_k, label='SML')
    ax.set_title('Security Market Line (SML)')
    ax.set_xlabel("Beta (β)")
    ax.set_ylabel("Mean Return (Annualized)")
    ax.grid(True)
    return fig


st.set_page_config(layout="wide")
st.title("Portfolio Analysis with CAPM")

st.sidebar.header("User Controls")
selected_index = st.sidebar.selectbox("Choose Index to Analyze", ["BSE", "NSE"])
risk_free_rate = 0.05

path = "bsedata1.csv" if selected_index == "BSE" else "nsedata1.csv"

try:
    df = pd.read_csv(path)
    df.set_index('Date', inplace=True)
    df.dropna(inplace=True)

    st.header(f"Analysis for {selected_index}")

    index_stocks = df.columns[0:10]
    non_index_stocks = df.columns[10:20]
    market_col = df.columns[-1]

    stock_group = st.sidebar.radio("Select Stock Group", ["Index Stocks", "Non-Index Stocks"])

    selected_df = df[index_stocks] if stock_group == "Index Stocks" else df[non_index_stocks]
    
    st.subheader(f"Portfolio of {stock_group}")

    m = np.mean(selected_df, axis=0) * 252
    C = selected_df.cov() * 252

    col1, col2 = st.columns(2)

    with col1:
        st.write("### Efficient Frontier & Minimum Variance Curve")
        fig_ef, mu_market_calc, risk_market_calc = plot_efficient_frontier(m, C, risk_free_rate)
        
        if fig_ef:
            st.pyplot(fig_ef)
            st.metric(label="Calculated Optimal Portfolio Return", value=f"{mu_market_calc:.2%}")
            st.metric(label="Calculated Optimal Portfolio Risk (Std. Dev)", value=f"{risk_market_calc:.2%}")
        
    with col2:
        st.write("### Capital Market Line (CML)")
        st.info("The CML shows the relationship between expected return and total risk (standard deviation) for **efficient portfolios only**. Individual assets will lie below this line.")
        
        if mu_market_calc is not None:
            fig_cml = plot_capital_line(m, C, risk_free_rate, mu_market_calc, risk_market_calc)
            st.pyplot(fig_cml)
            
            slope_cml = (mu_market_calc - risk_free_rate) / risk_market_calc
            st.latex(f"E(R_p) = R_f + \\frac{{E(R_m) - R_f}}{{\\sigma_m}} \\sigma_p \\implies E(R_p) = {risk_free_rate:.2f} + {slope_cml:.2f} \\sigma_p")
            
            st.metric(label="Market Price of Risk (Sharpe Ratio)", value=f"{slope_cml:.2f}")
            st.caption("This value represents the excess return gained per unit of total risk for efficient portfolios.")

    st.divider()

    st.write("### Security Market Line (SML) & Beta Inferences")
    st.info("The SML shows the relationship between expected return and **systematic risk (beta)** for all assets. Assets above the line may be undervalued; those below may be overvalued.")

    market_return_annual = np.mean(df[market_col]) * 252
    market_var_annual = df[market_col].var() * 252
    
    fig_sml = plot_security_line(risk_free_rate, market_return_annual)

    betas = {}
    actual_returns = {}
    results = []

    for stock in selected_df.columns:
        cov_daily = selected_df[stock].cov(df[market_col])
        market_var_daily = df[market_col].var()
        beta = cov_daily / market_var_daily
        
        betas[stock] = beta
        actual_returns[stock] = m[stock]
        
        plt.figure(fig_sml.number)
        plt.scatter(beta, m[stock], label=stock)
        
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    st.pyplot(fig_sml)

    st.write("### Detailed Stock Analysis")
    for stock, beta in betas.items():
        expected_return = risk_free_rate + beta * (market_return_annual - risk_free_rate)
        actual_return = actual_returns[stock]
        
        total_variance = selected_df[stock].var() * 252
        systematic_risk = (beta**2) * market_var_annual
        specific_risk = total_variance - systematic_risk if total_variance > systematic_risk else 0
        
        inference = "Undervalued" if actual_return > expected_return else "Overvalued"
        results.append({
            "Stock": stock,
            "Beta (β)": beta,
            "Actual Annual Return": f"{actual_return:.2%}",
            "Expected (CAPM) Return": f"{expected_return:.2%}",
            "Inference": inference,
            "% Systematic Risk": f"{(systematic_risk / total_variance):.2%}" if total_variance > 0 else "N/A",
            "% Specific Risk": f"{(specific_risk / total_variance):.2%}" if total_variance > 0 else "N/A"
        })
    
    results_df = pd.DataFrame(results)
    st.dataframe(results_df, use_container_width=True)


except FileNotFoundError:
    st.error(f"Error: The data file '{path}' was not found. Please run 'download_data.py' first.")
except Exception as e:
    st.error(f"An error occurred: {e}")
