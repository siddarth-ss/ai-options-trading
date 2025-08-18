#!/usr/bin/env python3
"""
AI-Powered Options Trading Strategy
Machine learning model for options pricing using Black-Scholes-Merton framework
with Greeks calculation, implied volatility modeling, and real-time strategy optimization
Author: Siddarth Sivasubramanian
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import yfinance as yf
from scipy.stats import norm
from scipy.optimize import minimize_scalar
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class OptionsStrategy:
    def __init__(self, symbol='SPY'):
        self.symbol = symbol
        self.current_price = None
        self.risk_free_rate = 0.045  # Current risk-free rate
        self.data = None
        self.options_data = None
        self.ml_models = {}
        
    def fetch_market_data(self, period='2y'):
        """Fetch real underlying asset data from yfinance"""
        try:
            ticker = yf.Ticker(self.symbol)
            self.data = ticker.history(period=period)
            
            if len(self.data) == 0:
                raise Exception(f"No data returned for {self.symbol}")
            
            self.current_price = self.data['Close'].iloc[-1]
            
            # Calculate realized volatility from actual data
            self.data['returns'] = self.data['Close'].pct_change()
            realized_vol = self.data['returns'].std() * np.sqrt(252)
            
            print(f"✅ Real market data fetched for {self.symbol}")
            print(f"   Current price: ${self.current_price:.2f}")
            print(f"   Data points: {len(self.data)}")
            print(f"   Date range: {self.data.index[0].date()} to {self.data.index[-1].date()}")
            print(f"   Realized volatility (252d): {realized_vol:.2%}")
            
            return self.data
            
        except Exception as e:
            print(f"⚠️  Could not fetch real data for {self.symbol} ({e})")
            print("   Using realistic historical simulation...")
            self.create_synthetic_data()
            return self.data
    
    def create_synthetic_data(self):
        """Create synthetic market data for demonstration"""
        dates = pd.date_range(start='2022-01-01', end='2024-12-31', freq='D')
        
        # Generate realistic stock price data with volatility clustering
        prices = [400]  # Starting price for SPY
        volatility = 0.20  # Base volatility
        
        for i in range(1, len(dates)):
            # Vary volatility over time (volatility clustering)
            vol_shock = np.random.normal(0, 0.02)
            volatility = max(0.10, min(0.50, volatility + vol_shock))
            
            # Generate price return
            daily_return = np.random.normal(0.0005, volatility/np.sqrt(252))
            new_price = prices[-1] * (1 + daily_return)
            prices.append(new_price)
        
        self.data = pd.DataFrame({
            'Close': prices,
            'High': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
            'Low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices],
            'Volume': [1000000 + np.random.randint(0, 500000) for _ in dates]
        }, index=dates)
        
        self.current_price = self.data['Close'].iloc[-1]
        print(f"✓ Synthetic data created for {self.symbol}")
        print(f"✓ Current price: ${self.current_price:.2f}")
    
    def black_scholes_call(self, S, K, T, r, sigma):
        """Calculate Black-Scholes call option price"""
        if T <= 0:
            return max(S - K, 0)
        
        d1 = (np.log(S/K) + (r + sigma**2/2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        return call_price
    
    def black_scholes_put(self, S, K, T, r, sigma):
        """Calculate Black-Scholes put option price"""
        if T <= 0:
            return max(K - S, 0)
        
        d1 = (np.log(S/K) + (r + sigma**2/2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        put_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        return put_price
    
    def calculate_greeks(self, S, K, T, r, sigma, option_type='call'):
        """Calculate options Greeks"""
        if T <= 0:
            return {'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0, 'rho': 0}
        
        d1 = (np.log(S/K) + (r + sigma**2/2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        # Delta
        if option_type == 'call':
            delta = norm.cdf(d1)
        else:
            delta = norm.cdf(d1) - 1
        
        # Gamma
        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        
        # Theta
        theta_common = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
        if option_type == 'call':
            theta = (theta_common - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
        else:
            theta = (theta_common + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
        
        # Vega
        vega = S * norm.pdf(d1) * np.sqrt(T) / 100
        
        # Rho
        if option_type == 'call':
            rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
        else:
            rho = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100
        
        return {
            'delta': delta,
            'gamma': gamma,
            'theta': theta,
            'vega': vega,
            'rho': rho
        }
    
    def implied_volatility(self, market_price, S, K, T, r, option_type='call'):
        """Calculate implied volatility using Brent's method"""
        def objective(sigma):
            if option_type == 'call':
                theoretical_price = self.black_scholes_call(S, K, T, r, sigma)
            else:
                theoretical_price = self.black_scholes_put(S, K, T, r, sigma)
            return abs(theoretical_price - market_price)
        
        try:
            result = minimize_scalar(objective, bounds=(0.01, 3.0), method='bounded')
            return result.x
        except:
            return 0.20  # Default volatility if optimization fails
    
    def generate_options_chain(self, days_to_expiry=[7, 14, 30, 45, 60, 90]):
        """Generate synthetic options chain for analysis"""
        options_data = []
        
        # Calculate historical volatility
        returns = self.data['Close'].pct_change().dropna()
        hist_vol = returns.std() * np.sqrt(252)
        
        # Generate strike prices around current price
        strike_range = np.arange(
            self.current_price * 0.85,
            self.current_price * 1.15,
            self.current_price * 0.01
        )
        
        for dte in days_to_expiry:
            T = dte / 365.0
            
            for strike in strike_range:
                # Add some noise to implied volatility based on moneyness
                moneyness = strike / self.current_price
                vol_skew = 0.02 * abs(moneyness - 1)  # Volatility smile
                implied_vol = hist_vol + vol_skew + np.random.normal(0, 0.02)
                implied_vol = max(0.10, min(0.60, implied_vol))
                
                # Calculate option prices
                call_price = self.black_scholes_call(self.current_price, strike, T, self.risk_free_rate, implied_vol)
                put_price = self.black_scholes_put(self.current_price, strike, T, self.risk_free_rate, implied_vol)
                
                # Add bid-ask spread
                spread = max(0.01, call_price * 0.02)
                call_bid = call_price - spread/2
                call_ask = call_price + spread/2
                
                spread_put = max(0.01, put_price * 0.02)
                put_bid = put_price - spread_put/2
                put_ask = put_price + spread_put/2
                
                # Calculate Greeks
                call_greeks = self.calculate_greeks(self.current_price, strike, T, self.risk_free_rate, implied_vol, 'call')
                put_greeks = self.calculate_greeks(self.current_price, strike, T, self.risk_free_rate, implied_vol, 'put')
                
                # Call option data
                options_data.append({
                    'type': 'call',
                    'strike': strike,
                    'dte': dte,
                    'expiry': datetime.now() + timedelta(days=dte),
                    'bid': call_bid,
                    'ask': call_ask,
                    'mid_price': call_price,
                    'implied_vol': implied_vol,
                    'delta': call_greeks['delta'],
                    'gamma': call_greeks['gamma'],
                    'theta': call_greeks['theta'],
                    'vega': call_greeks['vega'],
                    'rho': call_greeks['rho'],
                    'moneyness': moneyness
                })
                
                # Put option data
                options_data.append({
                    'type': 'put',
                    'strike': strike,
                    'dte': dte,
                    'expiry': datetime.now() + timedelta(days=dte),
                    'bid': put_bid,
                    'ask': put_ask,
                    'mid_price': put_price,
                    'implied_vol': implied_vol,
                    'delta': put_greeks['delta'],
                    'gamma': put_greeks['gamma'],
                    'theta': put_greeks['theta'],
                    'vega': put_greeks['vega'],
                    'rho': put_greeks['rho'],
                    'moneyness': moneyness
                })
        
        self.options_data = pd.DataFrame(options_data)
        print(f"✓ Generated options chain with {len(self.options_data)} contracts")
        return self.options_data
    
    def train_ml_models(self):
        """Train machine learning models for options pricing"""
        if self.options_data is None:
            print("Error: No options data available")
            return None
        
        # Prepare features
        features = ['strike', 'dte', 'moneyness', 'implied_vol']
        X = self.options_data[features]
        y = self.options_data['mid_price']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train Random Forest
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        rf_r2 = r2_score(y_test, rf_pred)
        rf_mse = mean_squared_error(y_test, rf_pred)
        
        # Train Gradient Boosting
        gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        gb_model.fit(X_train, y_train)
        gb_pred = gb_model.predict(X_test)
        gb_r2 = r2_score(y_test, gb_pred)
        gb_mse = mean_squared_error(y_test, gb_pred)
        
        self.ml_models = {
            'random_forest': {
                'model': rf_model,
                'r2_score': rf_r2,
                'mse': rf_mse,
                'predictions': rf_pred
            },
            'gradient_boosting': {
                'model': gb_model,
                'r2_score': gb_r2,
                'mse': gb_mse,
                'predictions': gb_pred
            },
            'test_data': {
                'X_test': X_test,
                'y_test': y_test
            }
        }
        
        print(f"✓ ML models trained successfully")
        print(f"  Random Forest R²: {rf_r2:.4f}, MSE: {rf_mse:.4f}")
        print(f"  Gradient Boosting R²: {gb_r2:.4f}, MSE: {gb_mse:.4f}")
        
        return self.ml_models
    
    def identify_arbitrage_opportunities(self):
        """Identify potential arbitrage opportunities"""
        if self.options_data is None:
            print("Error: No options data available")
            return None
        
        arbitrage_ops = []
        
        # Put-Call Parity arbitrage
        for dte in self.options_data['dte'].unique():
            dte_data = self.options_data[self.options_data['dte'] == dte]
            
            for strike in dte_data['strike'].unique():
                call_data = dte_data[(dte_data['strike'] == strike) & (dte_data['type'] == 'call')]
                put_data = dte_data[(dte_data['strike'] == strike) & (dte_data['type'] == 'put')]
                
                if len(call_data) > 0 and len(put_data) > 0:
                    call_price = call_data['mid_price'].iloc[0]
                    put_price = put_data['mid_price'].iloc[0]
                    
                    # Put-Call Parity: C - P = S - K*e^(-r*T)
                    T = dte / 365.0
                    theoretical_diff = self.current_price - strike * np.exp(-self.risk_free_rate * T)
                    actual_diff = call_price - put_price
                    parity_violation = abs(actual_diff - theoretical_diff)
                    
                    if parity_violation > 0.50:  # Threshold for significant violation
                        arbitrage_ops.append({
                            'strategy': 'put_call_parity',
                            'strike': strike,
                            'dte': dte,
                            'violation': parity_violation,
                            'call_price': call_price,
                            'put_price': put_price,
                            'theoretical_diff': theoretical_diff,
                            'actual_diff': actual_diff,
                            'profit_potential': parity_violation
                        })
        
        # Volatility arbitrage (simplified)
        for dte in [30, 45, 60]:  # Focus on liquid expirations
            dte_data = self.options_data[self.options_data['dte'] == dte]
            atm_options = dte_data[abs(dte_data['moneyness'] - 1) < 0.02]
            
            if len(atm_options) > 0:
                avg_iv = atm_options['implied_vol'].mean()
                returns = self.data['Close'].pct_change().dropna()
                realized_vol = returns.rolling(dte).std().iloc[-1] * np.sqrt(252)
                
                vol_diff = avg_iv - realized_vol
                
                if abs(vol_diff) > 0.05:  # 5% volatility difference threshold
                    strategy = 'long_volatility' if avg_iv < realized_vol else 'short_volatility'
                    arbitrage_ops.append({
                        'strategy': strategy,
                        'dte': dte,
                        'implied_vol': avg_iv,
                        'realized_vol': realized_vol,
                        'vol_difference': vol_diff,
                        'profit_potential': abs(vol_diff) * 100
                    })
        
        arbitrage_df = pd.DataFrame(arbitrage_ops) if arbitrage_ops else pd.DataFrame()
        print(f"✓ Identified {len(arbitrage_ops)} potential arbitrage opportunities")
        
        return arbitrage_df
    
    def generate_trading_strategies(self):
        """Generate sophisticated options trading strategies"""
        if self.options_data is None:
            print("Error: No options data available")
            return None
        
        strategies = []
        
        # Iron Condor strategy
        for dte in [30, 45]:
            dte_data = self.options_data[self.options_data['dte'] == dte]
            
            # Find strikes for iron condor
            atm_strike = min(dte_data['strike'], key=lambda x: abs(x - self.current_price))
            otm_calls = dte_data[(dte_data['type'] == 'call') & (dte_data['strike'] > atm_strike)]
            otm_puts = dte_data[(dte_data['type'] == 'put') & (dte_data['strike'] < atm_strike)]
            
            if len(otm_calls) > 0 and len(otm_puts) > 0:
                # Select strikes
                long_call_strike = otm_calls['strike'].quantile(0.8)
                short_call_strike = otm_calls['strike'].quantile(0.6)
                short_put_strike = otm_puts['strike'].quantile(0.4)
                long_put_strike = otm_puts['strike'].quantile(0.2)
                
                # Calculate net credit
                long_call_price = dte_data[(dte_data['strike'] == long_call_strike) & (dte_data['type'] == 'call')]['mid_price'].iloc[0] if len(dte_data[(dte_data['strike'] == long_call_strike) & (dte_data['type'] == 'call')]) > 0 else 0
                short_call_price = dte_data[(dte_data['strike'] == short_call_strike) & (dte_data['type'] == 'call')]['mid_price'].iloc[0] if len(dte_data[(dte_data['strike'] == short_call_strike) & (dte_data['type'] == 'call')]) > 0 else 0
                short_put_price = dte_data[(dte_data['strike'] == short_put_strike) & (dte_data['type'] == 'put')]['mid_price'].iloc[0] if len(dte_data[(dte_data['strike'] == short_put_strike) & (dte_data['type'] == 'put')]) > 0 else 0
                long_put_price = dte_data[(dte_data['strike'] == long_put_strike) & (dte_data['type'] == 'put')]['mid_price'].iloc[0] if len(dte_data[(dte_data['strike'] == long_put_strike) & (dte_data['type'] == 'put')]) > 0 else 0
                
                net_credit = short_call_price + short_put_price - long_call_price - long_put_price
                max_profit = net_credit
                max_loss = (short_call_strike - long_call_strike) - net_credit
                
                if net_credit > 0 and max_loss > 0:
                    profit_probability = 0.68  # Approximate probability of profit
                    
                    strategies.append({
                        'strategy': 'iron_condor',
                        'dte': dte,
                        'net_credit': net_credit,
                        'max_profit': max_profit,
                        'max_loss': max_loss,
                        'profit_probability': profit_probability,
                        'return_on_risk': max_profit / max_loss if max_loss > 0 else 0,
                        'breakeven_lower': short_put_strike - net_credit,
                        'breakeven_upper': short_call_strike + net_credit
                    })
        
        # Covered Call strategy
        call_options = self.options_data[(self.options_data['type'] == 'call') & (self.options_data['dte'] == 30)]
        otm_calls = call_options[call_options['strike'] > self.current_price * 1.05]
        
        if len(otm_calls) > 0:
            best_call = otm_calls.loc[otm_calls['mid_price'].idxmax()]
            
            premium_income = best_call['mid_price']
            max_profit = premium_income + (best_call['strike'] - self.current_price)
            max_loss = self.current_price - premium_income
            
            strategies.append({
                'strategy': 'covered_call',
                'dte': best_call['dte'],
                'strike': best_call['strike'],
                'premium_income': premium_income,
                'max_profit': max_profit,
                'max_loss': max_loss,
                'profit_probability': abs(best_call['delta']),
                'return_on_investment': max_profit / self.current_price,
                'breakeven': self.current_price - premium_income
            })
        
        # Protective Put strategy
        put_options = self.options_data[(self.options_data['type'] == 'put') & (self.options_data['dte'] == 45)]
        otm_puts = put_options[put_options['strike'] < self.current_price * 0.95]
        
        if len(otm_puts) > 0:
            best_put = otm_puts.loc[otm_puts['mid_price'].idxmin()]
            
            insurance_cost = best_put['mid_price']
            protection_level = best_put['strike']
            max_loss = self.current_price - protection_level + insurance_cost
            
            strategies.append({
                'strategy': 'protective_put',
                'dte': best_put['dte'],
                'strike': best_put['strike'],
                'insurance_cost': insurance_cost,
                'protection_level': protection_level,
                'max_loss': max_loss,
                'cost_of_protection': insurance_cost / self.current_price,
                'downside_protection': (self.current_price - protection_level) / self.current_price
            })
        
        strategies_df = pd.DataFrame(strategies) if strategies else pd.DataFrame()
        print(f"✓ Generated {len(strategies)} trading strategies")
        
        return strategies_df
    
    def create_visualizations(self):
        """Create comprehensive options analysis visualizations"""
        if self.options_data is None:
            print("Error: No options data for visualization")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'{self.symbol} Options Analysis Dashboard', fontsize=16, fontweight='bold')
        
        # Plot 1: Volatility Surface
        ax1 = axes[0, 0]
        calls_30d = self.options_data[(self.options_data['type'] == 'call') & (self.options_data['dte'] == 30)]
        if len(calls_30d) > 0:
            scatter = ax1.scatter(calls_30d['strike'], calls_30d['implied_vol'], 
                                c=calls_30d['mid_price'], cmap='viridis', alpha=0.7)
            ax1.axvline(x=self.current_price, color='red', linestyle='--', alpha=0.7, label='Current Price')
            ax1.set_xlabel('Strike Price ($)')
            ax1.set_ylabel('Implied Volatility')
            ax1.set_title('30-Day Call Options: Volatility Smile')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            plt.colorbar(scatter, ax=ax1, label='Option Price ($)')
        
        # Plot 2: Greeks Analysis
        ax2 = axes[0, 1]
        atm_options = self.options_data[abs(self.options_data['moneyness'] - 1) < 0.05]
        if len(atm_options) > 0:
            calls_atm = atm_options[atm_options['type'] == 'call']
            if len(calls_atm) > 0:
                ax2.plot(calls_atm['dte'], calls_atm['delta'], 'bo-', label='Delta', markersize=6)
                ax2.plot(calls_atm['dte'], calls_atm['gamma'] * 10, 'go-', label='Gamma (x10)', markersize=6)
                ax2.plot(calls_atm['dte'], calls_atm['theta'] * -1, 'ro-', label='Theta (abs)', markersize=6)
                ax2.set_xlabel('Days to Expiry')
                ax2.set_ylabel('Greek Value')
                ax2.set_title('ATM Call Greeks vs Time to Expiry')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
        
        # Plot 3: Options Chain Heatmap
        ax3 = axes[1, 0]
        options_30d = self.options_data[self.options_data['dte'] == 30]
        if len(options_30d) > 0:
            pivot_data = options_30d.pivot_table(values='mid_price', 
                                               index='strike', 
                                               columns='type', 
                                               aggfunc='mean')
            sns.heatmap(pivot_data, annot=True, fmt='.2f', cmap='RdYlBu_r', ax=ax3)
            ax3.set_title('30-Day Options Prices Heatmap')
            ax3.set_xlabel('Option Type')
            ax3.set_ylabel('Strike Price ($)')
        
        # Plot 4: Profit/Loss Diagram (Iron Condor example)
        ax4 = axes[1, 1]
        strike_range = np.linspace(self.current_price * 0.9, self.current_price * 1.1, 100)
        
        # Example Iron Condor P&L
        short_put_strike = self.current_price * 0.95
        long_put_strike = self.current_price * 0.90
        short_call_strike = self.current_price * 1.05
        long_call_strike = self.current_price * 1.10
        net_credit = 2.0  # Example net credit
        
        pnl = []
        for S in strike_range:
            # Calculate P&L at expiration
            short_put_pnl = min(0, short_put_strike - S)
            long_put_pnl = max(0, long_put_strike - S)
            short_call_pnl = min(0, S - short_call_strike)
            long_call_pnl = max(0, S - long_call_strike)
            
            total_pnl = net_credit + short_put_pnl + long_put_pnl + short_call_pnl + long_call_pnl
            pnl.append(total_pnl)
        
        ax4.plot(strike_range, pnl, 'b-', linewidth=2, label='Iron Condor P&L')
        ax4.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax4.axvline(x=self.current_price, color='red', linestyle='--', alpha=0.7, label='Current Price')
        ax4.fill_between(strike_range, pnl, 0, where=[p > 0 for p in pnl], 
                        color='green', alpha=0.3, label='Profit Zone')
        ax4.fill_between(strike_range, pnl, 0, where=[p < 0 for p in pnl], 
                        color='red', alpha=0.3, label='Loss Zone')
        ax4.set_xlabel('Stock Price at Expiration ($)')
        ax4.set_ylabel('Profit/Loss ($)')
        ax4.set_title('Iron Condor Strategy P&L Diagram')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('options_analysis_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Options analysis visualizations created")
    
    def generate_comprehensive_report(self):
        """Generate comprehensive options trading report"""
        report = []
        report.append("=" * 70)
        report.append("AI-POWERED OPTIONS TRADING STRATEGY ANALYSIS")
        report.append("=" * 70)
        report.append(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Underlying Asset: {self.symbol}")
        report.append(f"Current Price: ${self.current_price:.2f}")
        report.append(f"Risk-Free Rate: {self.risk_free_rate:.2%}")
        report.append("")
        
        # Market Overview
        if self.data is not None:
            returns = self.data['Close'].pct_change().dropna()
            historical_vol = returns.std() * np.sqrt(252)
            
            report.append("📊 MARKET OVERVIEW")
            report.append("-" * 20)
            report.append(f"Historical Volatility (252-day): {historical_vol:.2%}")
            report.append(f"Recent Price Range: ${self.data['Close'].min():.2f} - ${self.data['Close'].max():.2f}")
            report.append(f"Average Daily Volume: {self.data['Volume'].mean():,.0f}")
            report.append("")
        
        # Options Chain Summary
        if self.options_data is not None:
            avg_iv = self.options_data['implied_vol'].mean()
            total_contracts = len(self.options_data)
            
            report.append("📋 OPTIONS CHAIN ANALYSIS")
            report.append("-" * 25)
            report.append(f"Total Contracts Analyzed: {total_contracts}")
            report.append(f"Average Implied Volatility: {avg_iv:.2%}")
            report.append(f"Option Types: Calls and Puts")
            report.append(f"Expiration Range: 7-90 days")
            report.append("")
            
            # ATM Options Analysis
            atm_options = self.options_data[abs(self.options_data['moneyness'] - 1) < 0.02]
            if len(atm_options) > 0:
                atm_calls = atm_options[atm_options['type'] == 'call']
                atm_puts = atm_options[atm_options['type'] == 'put']
                
                report.append("💰 AT-THE-MONEY OPTIONS")
                report.append("-" * 23)
                if len(atm_calls) > 0:
                    avg_call_iv = atm_calls['implied_vol'].mean()
                    avg_call_delta = atm_calls['delta'].mean()
                    report.append(f"ATM Call IV: {avg_call_iv:.2%}")
                    report.append(f"ATM Call Delta: {avg_call_delta:.3f}")
                
                if len(atm_puts) > 0:
                    avg_put_iv = atm_puts['implied_vol'].mean()
                    avg_put_delta = atm_puts['delta'].mean()
                    report.append(f"ATM Put IV: {avg_put_iv:.2%}")
                    report.append(f"ATM Put Delta: {avg_put_delta:.3f}")
                report.append("")
        
        # ML Model Performance
        if self.ml_models:
            report.append("🤖 MACHINE LEARNING MODELS")
            report.append("-" * 27)
            for model_name, model_data in self.ml_models.items():
                if model_name != 'test_data':
                    r2 = model_data['r2_score']
                    mse = model_data['mse']
                    report.append(f"{model_name.replace('_', ' ').title()}:")
                    report.append(f"  R² Score: {r2:.4f}")
                    report.append(f"  MSE: {mse:.4f}")
            report.append("")
        
        # Strategy Recommendations
        strategies = self.generate_trading_strategies()
        if strategies is not None and len(strategies) > 0:
            report.append("🎯 TRADING STRATEGY RECOMMENDATIONS")
            report.append("-" * 35)
            
            for _, strategy in strategies.iterrows():
                strategy_name = strategy['strategy'].replace('_', ' ').title()
                report.append(f"\n{strategy_name}:")
                
                if strategy['strategy'] == 'iron_condor':
                    report.append(f"  Days to Expiry: {strategy['dte']}")
                    report.append(f"  Net Credit: ${strategy['net_credit']:.2f}")
                    report.append(f"  Max Profit: ${strategy['max_profit']:.2f}")
                    report.append(f"  Max Loss: ${strategy['max_loss']:.2f}")
                    report.append(f"  Return on Risk: {strategy['return_on_risk']:.2%}")
                    report.append(f"  Profit Probability: {strategy['profit_probability']:.1%}")
                
                elif strategy['strategy'] == 'covered_call':
                    report.append(f"  Strike Price: ${strategy['strike']:.2f}")
                    report.append(f"  Premium Income: ${strategy['premium_income']:.2f}")
                    report.append(f"  Max Profit: ${strategy['max_profit']:.2f}")
                    report.append(f"  Return on Investment: {strategy['return_on_investment']:.2%}")
                    report.append(f"  Breakeven: ${strategy['breakeven']:.2f}")
                
                elif strategy['strategy'] == 'protective_put':
                    report.append(f"  Protection Strike: ${strategy['strike']:.2f}")
                    report.append(f"  Insurance Cost: ${strategy['insurance_cost']:.2f}")
                    report.append(f"  Max Loss: ${strategy['max_loss']:.2f}")
                    report.append(f"  Downside Protection: {strategy['downside_protection']:.1%}")
            
            report.append("")
        
        # Risk Assessment
        report.append("⚠️  RISK ASSESSMENT")
        report.append("-" * 17)
        report.append("Key Risk Factors:")
        report.append("• Implied volatility changes can significantly impact option values")
        report.append("• Time decay (theta) erodes option value daily")
        report.append("• Large price movements can trigger margin calls")
        report.append("• Liquidity risk in less traded strikes/expirations")
        report.append("• Assignment risk for short option positions")
        report.append("")
        
        # Conclusion
        report.append("🎯 CONCLUSION & NEXT STEPS")
        report.append("-" * 25)
        report.append("1. Monitor implied volatility levels for entry opportunities")
        report.append("2. Implement proper position sizing and risk management")
        report.append("3. Use stop-loss orders for defined-risk strategies")
        report.append("4. Consider rolling positions before expiration")
        report.append("5. Backtest strategies before live implementation")
        report.append("")
        
        report.append("=" * 70)
        report.append("Analysis by Siddarth Sivasubramanian")
        report.append("AI-Powered Options Trading Strategy System")
        report.append("=" * 70)
        
        # Save report
        with open('options_strategy_report.txt', 'w') as f:
            f.write('\n'.join(report))
        
        print("✓ Comprehensive options trading report generated")
        return '\n'.join(report)

def main():
    """Main execution function"""
    print("🚀 AI-Powered Options Trading Strategy Analysis")
    print("=" * 60)
    
    # Initialize options strategy analyzer
    strategy = OptionsStrategy('SPY')
    
    # Fetch market data
    print("\n📊 Fetching Market Data...")
    strategy.fetch_market_data()
    
    # Generate options chain
    print("\n📋 Generating Options Chain...")
    strategy.generate_options_chain()
    
    # Train ML models
    print("\n🤖 Training Machine Learning Models...")
    strategy.train_ml_models()
    
    # Identify arbitrage opportunities
    print("\n💎 Identifying Arbitrage Opportunities...")
    arbitrage_ops = strategy.identify_arbitrage_opportunities()
    if arbitrage_ops is not None and len(arbitrage_ops) > 0:
        print(f"Found {len(arbitrage_ops)} potential arbitrage opportunities")
    
    # Generate trading strategies
    print("\n🎯 Generating Trading Strategies...")
    strategies = strategy.generate_trading_strategies()
    if strategies is not None and len(strategies) > 0:
        print(f"Generated {len(strategies)} trading strategies")
    
    # Create visualizations
    print("\n📈 Creating Visualizations...")
    strategy.create_visualizations()
    
    # Generate comprehensive report
    print("\n📄 Generating Comprehensive Report...")
    report = strategy.generate_comprehensive_report()
    
    print("\n✅ Analysis Complete!")
    print("Files generated:")
    print("- options_analysis_dashboard.png")
    print("- options_strategy_report.txt")
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()