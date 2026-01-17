import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


# Binomial option pricing (European)

def binomial_option_price(S0, K, T, r, sigma, N=30, option_type="call"):
    dt = T / N
    q= 0.0035                                                       # q is assumed to be 0.0035 ( Found in the previous task A )
    u = np.exp(sigma * np.sqrt(dt))                               
    d = 1.0 / u
    disc = np.exp(-r * dt)
    p = (np.exp((r-q)* dt) - d) / (u - d)   # risk-neutral prob

    # if parameters are weird and p goes outside (0,1)
    if p < 0.0 or p > 1.0:
        return 0.0

    # stock prices at expiry (time N)
    stock_T = np.array([S0 * (u ** j) * (d ** (N - j)) for j in range(N + 1)])

    # option payoff at expiry
    if option_type == "call":
        option_vals = np.maximum(stock_T - K, 0.0)
    else:
        option_vals = np.maximum(K - stock_T, 0.0)

    # roll back the tree to today
    for _ in range(N - 1, -1, -1):
        option_vals = disc * (p * option_vals[1:] + (1 - p) * option_vals[:-1])

    return float(option_vals[0])

# Synthetic call payoff = stock + put

def synthetic_call_payoff(S0, ST, K):
    # long stock: (ST - S0)
    # long put  : max(K - ST, 0)
    return (ST - S0) + max(K - ST, 0.0)



# Build table: 3 months of actual vs synthetic call

def synthetic_vs_actual_call():
    # pull Reliance data
    data = yf.download(
        "RELIANCE.NS",
        start="2023-01-01",
        auto_adjust=False,
    )

    # sometimes yfinance gives MultiIndex columns, flatten it
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # just keep close prices
    data = data[["Close"]].dropna()

    # daily returns and 60-day rolling vol (annualised)
    returns = data["Close"].pct_change()
    sigma_annual = returns.rolling(60).std() * np.sqrt(252)
    data["sigma"] = sigma_annual

    # throw away rows where sigma is NaN
    data = data.dropna(subset=["sigma"])
    if len(data) == 0:
        raise ValueError("No rows with valid sigma; check data range.")

    all_dates = data.index
    all_months = all_dates.to_period("M")
    unique_months = pd.unique(all_months)

    # look at at most last 6 months, from newest to oldest
    candidate_months = list(unique_months[-6:])[::-1]

    r = 0.06           # risk-free rate
    horizon_days = 30  # 1-month horizon
    T = horizon_days / 252.0
    steps = 30

    results = []

    for m in candidate_months:
        # trading days for this calendar month
        month_mask = all_months == m
        month_dates = all_dates[month_mask]
        if len(month_dates) == 0:
            continue

        # first trading day of that month
        start_date = month_dates[0]

        S0 = float(data.loc[start_date, "Close"])
        sigma = float(data.loc[start_date, "sigma"])

        # ATM strike, rounded to nearest 50
        K = round(S0 / 50.0) * 50.0

        # price call and put with binomial model
        call_price = binomial_option_price(S0, K, T, r, sigma,
                                           N=steps, option_type="call")
        put_price = binomial_option_price(S0, K, T, r, sigma,
                                          N=steps, option_type="put")

        # expiry ~30 calendar days later → pick the next trading day after that
        target = start_date + pd.Timedelta(days=horizon_days)
        end_pos = all_dates.searchsorted(target)
        if end_pos >= len(all_dates):
            # not enough future data, skip this month
            continue

        end_date = all_dates[end_pos]
        ST = float(data.loc[end_date, "Close"])

        # actual call (bought at t=0, held to expiry)
        actual_call_payoff = max(ST - K, 0.0)

        # synthetic call = long stock + long put
        synthetic_payoff = synthetic_call_payoff(S0, ST, K)

        results.append({
            "Start Date": start_date.date(),
            "End Date": end_date.date(),
            "S0": S0,
            "ST": ST,
            "Strike": K,
            "Sigma": sigma,
            "Call Premium": call_price,
            "Put Premium": put_price,
            "Actual Call Cost": call_price,
            "Synthetic Cost": S0 + put_price,
            "Actual Call Payoff": actual_call_payoff,
            "Synthetic Payoff": synthetic_payoff,
            "Actual Call P&L": actual_call_payoff - call_price,
            "Synthetic P&L": synthetic_payoff - (S0 + put_price),
        })

        # we only need 3 months
        if len(results) == 3:
            break

    return pd.DataFrame(results)

# Run + payoff plot

if __name__ == "__main__":
    df = synthetic_vs_actual_call()

    # show 2 decimal places when printing
    pd.set_option("display.float_format", lambda x: f"{x:0.2f}")
    print(df.to_string(index=False))

    # pick one row to draw payoff (0, 1, or 2)
    row = df.iloc[0]

    S0 = row["S0"]
    K = row["Strike"]

    # possible expiry prices around strike
    S_range = np.linspace(0.6 * K, 1.4 * K, 200)

    # payoff of actual call and synthetic call at expiry
    call_payoff = np.maximum(S_range - K, 0.0)
    synthetic_payoff = (S_range - S0) + np.maximum(K - S_range, 0.0)

    plt.figure(figsize=(8, 5))
    plt.axhline(0, linewidth=1)
    plt.plot(S_range, call_payoff, label="Actual Call Payoff")
    plt.plot(S_range, synthetic_payoff, "--", label="Synthetic Call Payoff (Stock + Put)")

    plt.xlabel("Stock Price at Expiry $S_T$")
    plt.ylabel("Payoff per unit")
    plt.title(f"Payoff Comparison\nStart {row['Start Date']}, Strike K = {K:.0f}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
