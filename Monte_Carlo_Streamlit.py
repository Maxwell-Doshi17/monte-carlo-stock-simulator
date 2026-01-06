import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
#%%
plt.style.use("dark_background")

st.set_page_config(page_title="Monte Carlo Stock Simulator", layout="wide")

st.title("Monte Carlo Stock Price Simulation Using Stochastic Processes")

st.markdown(
    """
    This app uses historical price data with a variety of different models (Geometric Brownian Motion, Ornstein–Uhlenbeck, Jump Diffusion)
     to simulate multiple possible future stock price paths.
    
    Helpful Notes: 
    - Data with 1 minute intervals only extends back 5 days 
    - There are 19-23 trading days in a month and 250-252 trading days in a year
    """
)






#%% -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Simulation Parameters")

ticker1 = st.sidebar.text_input("Ticker Symbol", value="AAPL")
period = st.sidebar.selectbox(
    "Historical Period",
    ["5d", "1mo", "3mo", "6mo", "1y", "2y", "5y"],
    index=0
)

interval = st.sidebar.selectbox(
    "Data Interval",
    ["1d", "1h", "1m"],
    index=2
)

future_period_start = st.sidebar.number_input(
    "Future Period (Days)",
    min_value=1.0,
    max_value=1260.0,
    value=1.0,
    step=1.0
)
future_period_y = future_period_start / 252
n_simulations = st.sidebar.slider(
    "Number of Simulations",
    min_value=100,
    max_value=10000,
    value=1000,
    step=100
)

run_sim = st.sidebar.button("Run Simulation")

# -----------------------------
# GBM
# -----------------------------
def gbm_monte_carlo_simulation(ticker1, period, interval, future_period_y, n_simulations):
    this_ticker = yf.Ticker(ticker1)
    df = this_ticker.history(period=period, interval=interval)
    prices = df["Close"]
    log_returns = np.log(prices / prices.shift(1)).dropna()
    if interval.endswith("d"):
        steps_per_year = 252
    elif interval.endswith("m"):
        steps_per_year = 252 * 390
    elif interval.endswith("h"):
        steps_per_year = int(252 * 6.5)
    else:
        steps_per_year = 252
    steps = int(round(future_period_y * steps_per_year))
    mu = log_returns.mean() * steps_per_year
    sigma = log_returns.std() * np.sqrt(steps_per_year)
    S0 = prices.iloc[-1]
    T = future_period_y
    dt = T / steps
    simulation_start_date = prices.index[-1]
    paths = np.zeros((steps, n_simulations))
    paths[0] = S0
    for t in range(1, steps):
        Z = np.random.standard_normal(n_simulations)
        paths[t] = paths[t-1] * np.exp(
            (mu - 0.5 * sigma ** 2) * dt
            + sigma * np.sqrt(dt) * Z
        )
    return paths, S0, simulation_start_date

#%%
# OU
def ou_monte_carlo_simulation(ticker1, period, interval, future_period_y, n_simulations):
    this_ticker = yf.Ticker(ticker1)
    df = this_ticker.history(period = period, interval = interval)
    prices = df["Close"]
    if interval.endswith('d'):
        steps_per_year = 252
    elif interval.endswith('m'):
        steps_per_year = 252 * 390
    elif interval.endswith('h'):
        steps_per_year = int(252 * 6.5)
    else:
        steps_per_year = 252 
    steps = int(round(future_period_y * steps_per_year))
    T = future_period_y
    dt = T / steps
    mu = prices.mean()          
    sigma = prices.diff().std() / np.sqrt(dt)
    theta = 1.0 / len(prices) * steps_per_year 
    S0 = prices.iloc[-1]
    simulation_start_date = prices.index[-1]
    paths = np.zeros((steps, n_simulations))
    paths[0] = S0
    for t in range(1, steps):
        Z = np.random.standard_normal(n_simulations)
        paths[t] = (
            paths[t-1]
            + theta * (mu - paths[t-1]) * dt
            + sigma * np.sqrt(dt) * Z
        )
    plt.figure(figsize=(10,6))
    plt.plot(paths, alpha=0.8)
    plt.title(f"Ornstein–Uhlenbeck Monte Carlo Simulation of {ticker1}")
    plt.xlabel("Time Steps")
    plt.ylabel("Price")
    plt.show()
    final_prices = paths[-1]
    plt.figure(figsize=(10,6))
    plt.hist(final_prices, bins=30)
    plt.title(f"Distribution of Simulated {ticker1} Prices")
    plt.xlabel("Price")
    plt.ylabel("Frequency")
    plt.show()
    return paths, S0, simulation_start_date

def jump_diffusion_monte_carlo_simulation(ticker1, period, interval, future_period_y, n_simulations):
    this_ticker = yf.Ticker(ticker1)
    df = this_ticker.history(period=period, interval=interval)
    prices = df["Close"].dropna()
    log_returns = np.log(prices / prices.shift(1)).dropna()
    jump_threshold_std = 2
    if interval.endswith('d'):
        steps_per_year = 252
    elif interval.endswith('m'):
        steps_per_year = 252 * 390
    elif interval.endswith('h'):
        steps_per_year = int(252 * 6.5)
    else:
        steps_per_year = 252
    steps = int(round(future_period_y * steps_per_year))
    T = future_period_y
    dt = T / steps
    mu = log_returns.mean() * steps_per_year
    sigma = log_returns.std() * np.sqrt(steps_per_year)
    S0 = prices.iloc[-1]
    simulation_start_date = prices.index[-1]
    threshold = jump_threshold_std * log_returns.std()
    jumps = log_returns[abs(log_returns) > threshold]
    if len(jumps) == 0:
        lambda_jump = 0.1 
        mu_J = 0
        sigma_J = 0
    else:
        years_of_data = len(log_returns) / steps_per_year
        lambda_jump = len(jumps) / years_of_data
        mu_J = jumps.mean()
        sigma_J = jumps.std()
    k = np.exp(mu_J + 0.5 * sigma_J**2) - 1
    paths = np.zeros((steps, n_simulations))
    paths[0] = S0
    for t in range(1, steps):
        Z = np.random.standard_normal(n_simulations)
        N = np.random.poisson(lambda_jump * dt, n_simulations)
        jump_term = np.zeros(n_simulations)
        for i in range(n_simulations):
            if N[i] > 0:
                jump_term[i] = np.sum(np.random.normal(mu_J, sigma_J, N[i]))
        paths[t] = paths[t-1] * np.exp(
            (mu - 0.5 * sigma**2 - lambda_jump * k) * dt
            + sigma * np.sqrt(dt) * Z
            + jump_term
        )
    plt.figure(figsize=(10,6))
    plt.plot(paths, alpha=0.8)
    plt.title(f"Jump Diffusion Monte Carlo of {ticker1}")
    plt.xlabel("Time Steps")
    plt.ylabel("Price")
    plt.show()
    final_prices = paths[-1]
    plt.figure(figsize=(10,6))
    plt.hist(final_prices, bins=30)
    plt.title(f"Distribution of Simulated {ticker1} Prices")
    plt.xlabel("Price")
    plt.ylabel("Frequency")
    plt.show()
    return paths, S0, simulation_start_date

#%%
# -----------------------------
# Run Simulation
# -----------------------------
if run_sim:
    tab_gbm, tab_ou, tab_jd = st.tabs(["Geometric Brownian Motion", "Ornstein–Uhlenbeck", "Jump Diffusion"])

    try:
        with tab_gbm:
            st.subheader(f"Geometric Brownian Motion Simulation Results for {ticker1}")
            paths, S0, simulation_start_date = gbm_monte_carlo_simulation(
                ticker1, period, interval, future_period_y, n_simulations
            )

            final_prices = paths[-1]
            simulation_mean = final_prices.mean()
        
            st.write("**Simulation Start Comes From Close at Time:**", simulation_start_date.strftime("%Y-%m-%d %H:%M"))
        
            col1, col2, col3 = st.columns(3)
            col1.metric("Simulation Start Price", f"${S0:.2f}")
            col2.metric("Mean Final Price of Simulations", f"${simulation_mean:.2f}")
            col3.metric("Simulations", n_simulations)


            prob_gain = (final_prices > S0).mean()
            st.write(f"Probability of Gain: {prob_gain:.2%}")
            prob_loss = (final_prices < S0).mean()
            st.write(f"Probability of Loss: {prob_loss:.2%}")


            # -------- Price Paths Plot --------
            fig1, ax1 = plt.subplots(figsize=(10, 5))
            ax1.plot(paths, alpha = 1)

            ax1.set_title(
                f"Monte Carlo Simulation of {ticker1} Price\n"
                f" in {int(future_period_y * 252)} Trading Day(s)"
            )
            ax1.set_xlabel("Steps")
            ax1.set_ylabel("Price")
            st.pyplot(fig1)

    # -------- Histogram Plot with Confidence Intervals --------
            mean_price = final_prices.mean()
            std_price = final_prices.std()

        # 68% CI → ±1σ
            ci68_low = mean_price - std_price
            ci68_high = mean_price + std_price

    # 95% CI → ±2σ
            ci95_low = mean_price - 2*std_price
            ci95_high = mean_price + 2*std_price

            fig2, ax2 = plt.subplots(figsize=(10,5))

    # Histogram of final prices
            ax2.hist(final_prices, bins=30, color='cyan', alpha=0.6)

    # Shade 68% CI
            ax2.axvspan(ci68_low, ci68_high, color='yellow', alpha=0.3, label='68% CI')

    # Shade 95% CI
            ax2.axvspan(ci95_low, ci95_high, color='orange', alpha=0.2, label='95% CI')

    # Add mean line
            ax2.axvline(mean_price, color='red', linestyle='dashed', linewidth=2, label='Mean')

    # Labels and legend
            ax2.set_title(f"Distribution of Final Prices for {ticker1}")
            ax2.set_xlabel("Price")
            ax2.set_ylabel("Frequency")
            ax2.legend()

    # Display in Streamlit
            st.pyplot(fig2)
            plt.close(fig2)
            st.write(f"Standard Deviation: ${std_price:.2f}")
            st.write(f"68% Confidence Interval: {ci68_low:.2f} – {ci68_high:.2f}")
            st.write(f"95% Confidence Interval: {ci95_low:.2f} – {ci95_high:.2f}")
        with tab_ou:
            st.subheader(f"Ornstein–Uhlenbeck Simulation Results for {ticker1}")
            paths, S0, simulation_start_date = ou_monte_carlo_simulation(
                ticker1, period, interval, future_period_y, n_simulations
            )

            final_prices = paths[-1]
            simulation_mean = final_prices.mean()
        
            st.write("**Simulation Start Comes From Close at Time:**", simulation_start_date.strftime("%Y-%m-%d %H:%M"))
        
            col1, col2, col3 = st.columns(3)
            col1.metric("Simulation Start Price", f"${S0:.2f}")
            col2.metric("Mean Final Price of Simulations", f"${simulation_mean:.2f}")
            col3.metric("Simulations", n_simulations)


            prob_gain = (final_prices > S0).mean()
            st.write(f"Probability of Gain: {prob_gain:.2%}")
            prob_loss = (final_prices < S0).mean()
            st.write(f"Probability of Loss: {prob_loss:.2%}")


            # -------- Price Paths Plot --------
            fig1, ax1 = plt.subplots(figsize=(10, 5))
            ax1.plot(paths, alpha = 1)

            ax1.set_title(
                f"Monte Carlo Simulation of {ticker1} Price\n"
                f" in {int(future_period_y * 252)} Trading Day(s)"
            )
            ax1.set_xlabel("Steps")
            ax1.set_ylabel("Price")
            st.pyplot(fig1)

    # -------- Histogram Plot with Confidence Intervals --------
            mean_price = final_prices.mean()
            std_price = final_prices.std()

        # 68% CI → ±1σ
            ci68_low = mean_price - std_price
            ci68_high = mean_price + std_price

    # 95% CI → ±2σ
            ci95_low = mean_price - 2*std_price
            ci95_high = mean_price + 2*std_price

            fig2, ax2 = plt.subplots(figsize=(10,5))

    # Histogram of final prices
            ax2.hist(final_prices, bins=30, color='cyan', alpha=0.6)

    # Shade 68% CI
            ax2.axvspan(ci68_low, ci68_high, color='yellow', alpha=0.3, label='68% CI')

    # Shade 95% CI
            ax2.axvspan(ci95_low, ci95_high, color='orange', alpha=0.2, label='95% CI')

    # Add mean line
            ax2.axvline(mean_price, color='red', linestyle='dashed', linewidth=2, label='Mean')

    # Labels and legend
            ax2.set_title(f"Distribution of Final Prices for {ticker1}")
            ax2.set_xlabel("Price")
            ax2.set_ylabel("Frequency")
            ax2.legend()

    # Display in Streamlit
            st.pyplot(fig2)
            plt.close(fig2)
            st.write(f"Standard Deviation: ${std_price:.2f}")
            st.write(f"68% Confidence Interval: {ci68_low:.2f} – {ci68_high:.2f}")
            st.write(f"95% Confidence Interval: {ci95_low:.2f} – {ci95_high:.2f}")

        with tab_jd: 
            st.subheader(f"Jump Diffusion Simulation Results for {ticker1}")
            paths, S0, simulation_start_date = jump_diffusion_monte_carlo_simulation(
                ticker1, period, interval, future_period_y, n_simulations
            )

            final_prices = paths[-1]
            simulation_mean = final_prices.mean()
        
            st.write("**Simulation Start Comes From Close at Time:**", simulation_start_date.strftime("%Y-%m-%d %H:%M"))
        
            col1, col2, col3 = st.columns(3)
            col1.metric("Simulation Start Price", f"${S0:.2f}")
            col2.metric("Mean Final Price of Simulations", f"${simulation_mean:.2f}")
            col3.metric("Simulations", n_simulations)


            prob_gain = (final_prices > S0).mean()
            st.write(f"Probability of Gain: {prob_gain:.2%}")
            prob_loss = (final_prices < S0).mean()
            st.write(f"Probability of Loss: {prob_loss:.2%}")


            # -------- Price Paths Plot --------
            fig1, ax1 = plt.subplots(figsize=(10, 5))
            ax1.plot(paths, alpha = 1)

            ax1.set_title(
                f"Monte Carlo Simulation of {ticker1} Price\n"
                f" in {int(future_period_y * 252)} Trading Day(s)"
            )
            ax1.set_xlabel("Steps")
            ax1.set_ylabel("Price")
            st.pyplot(fig1)

    # -------- Histogram Plot with Confidence Intervals --------
            mean_price = final_prices.mean()
            std_price = final_prices.std()

        # 68% CI → ±1σ
            ci68_low = mean_price - std_price
            ci68_high = mean_price + std_price

    # 95% CI → ±2σ
            ci95_low = mean_price - 2*std_price
            ci95_high = mean_price + 2*std_price

            fig2, ax2 = plt.subplots(figsize=(10,5))

    # Histogram of final prices
            ax2.hist(final_prices, bins=30, color='cyan', alpha=0.6)

    # Shade 68% CI
            ax2.axvspan(ci68_low, ci68_high, color='yellow', alpha=0.3, label='68% CI')

    # Shade 95% CI
            ax2.axvspan(ci95_low, ci95_high, color='orange', alpha=0.2, label='95% CI')

    # Add mean line
            ax2.axvline(mean_price, color='red', linestyle='dashed', linewidth=2, label='Mean')

    # Labels and legend
            ax2.set_title(f"Distribution of Final Prices for {ticker1}")
            ax2.set_xlabel("Price")
            ax2.set_ylabel("Frequency")
            ax2.legend()

    # Display in Streamlit
            st.pyplot(fig2)
            plt.close(fig2)
            st.write(f"Standard Deviation: ${std_price:.2f}")
            st.write(f"68% Confidence Interval: {ci68_low:.2f} – {ci68_high:.2f}")
            st.write(f"95% Confidence Interval: {ci95_low:.2f} – {ci95_high:.2f}")


    except Exception as e:
        st.error(f"Error running simulation: {e}")




    


