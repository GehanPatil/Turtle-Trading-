import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from io import BytesIO

def analyze_stock_characteristics(df):
    """
    Analyze stock characteristics for recommendation engine
    """
    try:
        # Calculate volatility metrics
        daily_returns = df['close'].pct_change().dropna()
        volatility = daily_returns.std() * 100  # Daily volatility %
        avg_daily_move = abs(daily_returns).mean() * 100
        
        # Calculate gap behavior
        gaps = ((df['OPEN'] - df['close'].shift(1)) / df['close'].shift(1) * 100).dropna()
        avg_gap = abs(gaps).mean()
        gap_frequency = (abs(gaps) > 2).sum() / len(gaps) * 100  # % of days with >2% gaps
        
        # Calculate trend consistency
        price_change_20d = df['close'].pct_change(20).dropna()
        trend_consistency = (price_change_20d > 0).sum() / len(price_change_20d) * 100
        
        # Calculate intraday volatility
        intraday_moves = ((df['HIGH'] - df['LOW']) / df['close'] * 100).mean()
        
        return {
            'daily_volatility': volatility,
            'avg_daily_move': avg_daily_move,
            'avg_gap': avg_gap,
            'gap_frequency': gap_frequency,
            'trend_consistency': trend_consistency,
            'intraday_volatility': intraday_moves
        }
    except:
        return None

def generate_strategy_recommendations(stock_name, stock_characteristics, historical_results):
    """
    Generate AI-powered strategy recommendations based on stock characteristics and historical performance
    """
    if not stock_characteristics or not historical_results:
        return {"error": "Insufficient data for recommendations"}
    
    volatility = stock_characteristics['daily_volatility']
    gap_freq = stock_characteristics['gap_frequency']
    trend_consistency = stock_characteristics['trend_consistency']
    intraday_vol = stock_characteristics['intraday_volatility']
    
    recommendations = []
    
    # Analyze historical performance
    strategy_performance = {}
    for strategy, (trades, metrics, balance) in historical_results.items():
        strategy_performance[strategy] = {
            'return': metrics['Total Return %'],
            'win_rate': metrics['Win Rate %'],
            'trades': metrics['Total Trades'],
            'avg_return': metrics['Average Return %']
        }
    
    # Sort strategies by performance
    sorted_strategies = sorted(strategy_performance.items(), 
                             key=lambda x: x[1]['return'], reverse=True)
    
    # Generate recommendations based on stock characteristics
    if volatility > 3.5:  # High volatility stock
        if gap_freq > 15:  # Frequent gaps
            primary_rec = {
                'strategy': '1:3 Risk-Reward',
                'confidence': 'High',
                'reasoning': f'High volatility ({volatility:.1f}%) with frequent gaps ({gap_freq:.1f}% of days) suggests quick profit-taking works best. 1:3 RR captures momentum before reversals.',
                'historical_performance': f"Achieved {strategy_performance.get('1_3_rr', {}).get('return', 0):.1f}% return with {strategy_performance.get('1_3_rr', {}).get('win_rate', 0):.1f}% win rate"
            }
        else:  # High vol but stable
            primary_rec = {
                'strategy': 'Trailing Stop (6%)',
                'confidence': 'High',
                'reasoning': f'High volatility ({volatility:.1f}%) but stable gap pattern suggests trailing stops can ride trends while protecting from sudden reversals.',
                'historical_performance': f"Achieved {strategy_performance.get('trailing_stop', {}).get('return', 0):.1f}% return with {strategy_performance.get('trailing_stop', {}).get('win_rate', 0):.1f}% win rate"
            }
    
    elif volatility < 2.0:  # Low volatility stock
        if trend_consistency > 60:  # Consistent trends
            primary_rec = {
                'strategy': 'EMA Exit (15-day)',
                'confidence': 'Medium',
                'reasoning': f'Low volatility ({volatility:.1f}%) with consistent trends ({trend_consistency:.1f}% upward bias) suits EMA exits for steady profit capture.',
                'historical_performance': f"Achieved {strategy_performance.get('ema_exit', {}).get('return', 0):.1f}% return with {strategy_performance.get('ema_exit', {}).get('win_rate', 0):.1f}% win rate"
            }
        else:  # Low vol but choppy
            primary_rec = {
                'strategy': '10-Day Low',
                'confidence': 'Medium',
                'reasoning': f'Low volatility ({volatility:.1f}%) but choppy trends ({trend_consistency:.1f}% consistency) requires responsive exits to avoid false breakouts.',
                'historical_performance': f"Achieved {strategy_performance.get('10_day_low', {}).get('return', 0):.1f}% return with {strategy_performance.get('10_day_low', {}).get('win_rate', 0):.1f}% win rate"
            }
    
    else:  # Medium volatility
        # Use best performing strategy from historical data
        best_strategy = sorted_strategies[0][0]
        primary_rec = {
            'strategy': best_strategy.replace('_', ' ').title(),
            'confidence': 'High',
            'reasoning': f'Medium volatility ({volatility:.1f}%) stock. Based on historical performance, this strategy showed strongest results.',
            'historical_performance': f"Achieved {sorted_strategies[0][1]['return']:.1f}% return with {sorted_strategies[0][1]['win_rate']:.1f}% win rate"
        }
    
    # Generate alternative recommendations
    alternative_strategies = []
    for strategy, perf in sorted_strategies[1:3]:  # Top 2-3 alternatives
        if perf['return'] > 5:  # Only if decent performance
            alternative_strategies.append({
                'strategy': strategy.replace('_', ' ').title(),
                'reasoning': f"Secondary option: {perf['return']:.1f}% return, {perf['win_rate']:.1f}% win rate",
                'performance': perf
            })
    
    # Generate warnings
    warnings = []
    worst_strategy = sorted_strategies[-1]
    if worst_strategy[1]['return'] < 0:
        warnings.append({
            'avoid_strategy': worst_strategy[0].replace('_', ' ').title(),
            'reason': f"Showed negative returns ({worst_strategy[1]['return']:.1f}%) and poor win rate ({worst_strategy[1]['win_rate']:.1f}%)"
        })
    
    return {
        'stock_name': stock_name,
        'stock_profile': {
            'volatility_level': 'High' if volatility > 3.5 else 'Low' if volatility < 2.0 else 'Medium',
            'gap_behavior': 'Frequent' if gap_freq > 15 else 'Rare',
            'trend_quality': 'Consistent' if trend_consistency > 60 else 'Choppy'
        },
        'primary_recommendation': primary_rec,
        'alternatives': alternative_strategies,
        'warnings': warnings,
        'characteristics': stock_characteristics
    }

def calculate_sharpe_ratio(balance_df):
    """
    Calculate simplified Sharpe Ratio using daily balance data
    """
    daily_returns = np.log(balance_df['balance'] / balance_df['balance'].shift(1))
    annualized_return = daily_returns.mean() * 252
    annualized_std = daily_returns.std() * np.sqrt(252)
    
    return annualized_return / annualized_std if annualized_std != 0 else 0

def load_nse_csv_data(file):
    """
    Load and clean NSE data from uploaded file
    """
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
        else:  # for excel files
            df = pd.read_excel(file)
            
        df.columns = [col.strip().upper() for col in df.columns]

        if 'CLOSE' in df.columns:
            df = df.rename(columns={'CLOSE': 'close'})

        required_columns = ['DATE', 'OPEN', 'HIGH', 'LOW', 'close']
        df = df[required_columns]

        df['DATE'] = pd.to_datetime(df['DATE'])
        df.set_index('DATE', inplace=True)
        df.sort_index(inplace=True)

        price_columns = ['OPEN', 'HIGH', 'LOW', 'close']
        for col in price_columns:
            if df[col].dtype == object:
                df[col] = df[col].str.replace(',', '')
            df[col] = pd.to_numeric(df[col], errors='coerce')

        df = df.dropna()
        return df
    except Exception as e:
        st.error(f"Error loading file {file.name}: {e}")
        return None

def get_stock_name(filename):
    """
    Extract stock name from filename
    """
    return filename.split('.')[0].upper()

def backtest_turtle_strategy(df, initial_capital=100000, exit_strategy='20_day_low'):
    """
    Backtest the turtle trading strategy with different exit strategies
    """
    try:
        # Calculate technical indicators
        df['55_day_high'] = df['HIGH'].rolling(window=55).max()
        df['20_day_low'] = df['LOW'].rolling(window=20).min()
        df['10_day_low'] = df['LOW'].rolling(window=10).min()
        df['close_to_high_pct'] = ((df['55_day_high'] - df['close']) / df['close']) * 100
        
        # Calculate EMAs
        df['ema_10'] = df['close'].ewm(span=10).mean()
        df['ema_15'] = df['close'].ewm(span=15).mean()

        positions = []
        daily_balance = []
        current_position = None
        waiting_for_entry = False
        gtt_price = None
        current_balance = initial_capital
        position_high = 0

        for i in range(55, len(df)):
            current_date = df.index[i]
            current_row = df.iloc[i]
            prev_row = df.iloc[i-1]

            daily_balance.append({
                'date': current_date,
                'balance': current_balance
            })

            # Entry Logic
            if current_position is None and not waiting_for_entry:
                if current_row['close_to_high_pct'] > 10:
                    waiting_for_entry = True
                    gtt_price = prev_row['55_day_high']

            elif waiting_for_entry:
                if current_row['55_day_high'] != gtt_price:
                    gtt_price = prev_row['55_day_high']

                if current_row['HIGH'] >= gtt_price:
                    shares = int(current_balance / gtt_price)
                    position_value = shares * gtt_price
                    
                    # Calculate initial risk for trailing stop and 1:3 RR
                    initial_stop = prev_row['20_day_low']
                    risk_per_share = gtt_price - initial_stop
                    target_price = gtt_price + (3 * risk_per_share)

                    current_position = {
                        'entry_date': current_date,
                        'entry_price': gtt_price,
                        'initial_stop': initial_stop,
                        'target_price': target_price,
                        'shares': shares,
                        'position_value': position_value,
                        'exit_strategy': exit_strategy
                    }
                    position_high = gtt_price  # Initialize position high
                    waiting_for_entry = False

            # Exit Logic
            elif current_position is not None:
                # Update position high
                if current_row['HIGH'] > position_high:
                    position_high = current_row['HIGH']
                
                exit_triggered = False
                exit_price = None
                exit_reason = None
                
                # Calculate profit percentage from entry
                current_profit_pct = ((current_row['close'] - current_position['entry_price']) / current_position['entry_price']) * 100
                
                if exit_strategy == '20_day_low':
                    current_position['stop_loss'] = prev_row['20_day_low']
                    if current_row['LOW'] <= current_position['stop_loss']:
                        exit_triggered = True
                        exit_price = current_position['stop_loss']
                        exit_reason = '20-day low hit'
                        
                elif exit_strategy == '10_day_low':
                    current_position['stop_loss'] = prev_row['10_day_low']
                    if current_row['LOW'] <= current_position['stop_loss']:
                        exit_triggered = True
                        exit_price = current_position['stop_loss']
                        exit_reason = '10-day low hit'
                        
                elif exit_strategy == '1_3_rr':
                    # Check if 1:3 target is hit first
                    if current_row['HIGH'] >= current_position['target_price']:
                        exit_triggered = True
                        exit_price = current_position['target_price']
                        exit_reason = '1:3 target reached'
                    # Otherwise check 20-day low stop
                    elif current_row['LOW'] <= prev_row['20_day_low']:
                        exit_triggered = True
                        exit_price = prev_row['20_day_low']
                        exit_reason = '20-day low stop hit'
                        
                elif exit_strategy == 'trailing_stop':
                    # Trailing stop: 6% below highest high (only if in profit)
                    trailing_stop_pct = 6
                    if current_profit_pct > 3:  # Only start trailing if up 3%+
                        trailing_stop_price = position_high * (1 - trailing_stop_pct/100)
                        if current_row['LOW'] <= trailing_stop_price:
                            exit_triggered = True
                            exit_price = trailing_stop_price
                            exit_reason = f'{trailing_stop_pct}% trailing stop hit'
                    # Fallback to 20-day low if not in profit
                    elif current_row['LOW'] <= prev_row['20_day_low']:
                        exit_triggered = True
                        exit_price = prev_row['20_day_low']
                        exit_reason = '20-day low stop hit'
                        
                elif exit_strategy == 'ema_exit':
                    # EMA exit: Close below EMA when in profit
                    if current_profit_pct > 3:  # Only if in profit
                        if current_row['close'] < prev_row['ema_15']:
                            exit_triggered = True
                            exit_price = current_row['close']
                            exit_reason = 'Close below 15-EMA'
                    # Fallback to 20-day low if not in profit
                    elif current_row['LOW'] <= prev_row['20_day_low']:
                        exit_triggered = True
                        exit_price = prev_row['20_day_low']
                        exit_reason = '20-day low stop hit'

                if exit_triggered:
                    current_position['exit_date'] = current_date
                    current_position['exit_price'] = exit_price
                    current_position['exit_reason'] = exit_reason
                    current_position['highest_price'] = position_high
                    current_position['max_profit_pct'] = ((position_high - current_position['entry_price']) / current_position['entry_price']) * 100
                    current_position['profit_loss'] = (
                        current_position['shares'] * 
                        (current_position['exit_price'] - current_position['entry_price'])
                    )
                    current_position['return_pct'] = (
                        (current_position['exit_price'] - current_position['entry_price'])
                        / current_position['entry_price'] * 100
                    )

                    current_balance += current_position['profit_loss']
                    positions.append(current_position)
                    current_position = None
                    position_high = 0

        # Create trades DataFrame
        trades_df = pd.DataFrame(positions)
        if not trades_df.empty:
            trades_df = trades_df[[
                'entry_date', 'exit_date', 'entry_price', 'exit_price', 'highest_price',
                'shares', 'profit_loss', 'return_pct', 'max_profit_pct', 'exit_reason'
            ]]
            # Format the numeric columns
            trades_df['entry_price'] = trades_df['entry_price'].round(2)
            trades_df['exit_price'] = trades_df['exit_price'].round(2)
            trades_df['highest_price'] = trades_df['highest_price'].round(2)
            trades_df['profit_loss'] = trades_df['profit_loss'].round(2)
            trades_df['return_pct'] = trades_df['return_pct'].round(2)
            trades_df['max_profit_pct'] = trades_df['max_profit_pct'].round(2)
            
        balance_df = pd.DataFrame(daily_balance)

        metrics = {
            'Strategy': exit_strategy.replace('_', ' ').title(),
            'Initial Capital': initial_capital,
            'Final Capital': current_balance,
            'Total Return %': ((current_balance - initial_capital) / initial_capital) * 100,
            'Total Trades': len(trades_df),
            'Winning Trades': len(trades_df[trades_df['profit_loss'] > 0]) if not trades_df.empty else 0,
            'Win Rate %': (len(trades_df[trades_df['profit_loss'] > 0]) / len(trades_df) * 100) if len(trades_df) > 0 else 0,
            'Average Return %': trades_df['return_pct'].mean() if not trades_df.empty else 0,
            'Average Max Profit %': trades_df['max_profit_pct'].mean() if not trades_df.empty else 0,
            'Sharpe Ratio': calculate_sharpe_ratio(balance_df)
        }

        return trades_df, metrics, balance_df

    except Exception as e:
        st.error(f"Error in backtesting: {e}")
        return None, None, None

def create_individual_excel(raw_data, all_results, stock_name, recommendations=None):
    """
    Create Excel file for individual stock with AI recommendations
    """
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        # Raw data sheet
        raw_data.to_excel(writer, sheet_name='Raw Data', index=True)
        
        # Summary comparison sheet
        summary_data = []
        for strategy_name, (trades, metrics, balance) in all_results.items():
            summary_data.append(metrics)
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='Strategy Comparison', index=False)
        
        # AI Recommendations sheet
        if recommendations and 'error' not in recommendations:
            rec_data = []
            
            # Stock profile
            rec_data.append(['Stock Profile', ''])
            rec_data.append(['Volatility Level', recommendations['stock_profile']['volatility_level']])
            rec_data.append(['Gap Behavior', recommendations['stock_profile']['gap_behavior']])
            rec_data.append(['Trend Quality', recommendations['stock_profile']['trend_quality']])
            rec_data.append(['', ''])
            
            # Primary recommendation
            rec_data.append(['Primary Recommendation', ''])
            primary = recommendations['primary_recommendation']
            rec_data.append(['Recommended Strategy', primary['strategy']])
            rec_data.append(['Confidence Level', primary['confidence']])
            rec_data.append(['Reasoning', primary['reasoning']])
            rec_data.append(['Historical Performance', primary['historical_performance']])
            rec_data.append(['', ''])
            
            # Alternatives
            if recommendations['alternatives']:
                rec_data.append(['Alternative Options', ''])
                for alt in recommendations['alternatives']:
                    rec_data.append([alt['strategy'], alt['reasoning']])
                rec_data.append(['', ''])
            
            # Warnings
            if recommendations['warnings']:
                rec_data.append(['Strategies to Avoid', ''])
                for warning in recommendations['warnings']:
                    rec_data.append([warning['avoid_strategy'], warning['reason']])
            
            rec_df = pd.DataFrame(rec_data, columns=['Category', 'Details'])
            rec_df.to_excel(writer, sheet_name='AI Recommendations', index=False)
        
        # Consolidated trades sheet with all strategies
        startrow = 0
        for strategy_name, (trades, metrics, balance) in all_results.items():
            # Write strategy header
            strategy_title = f"{strategy_name.replace('_', ' ').title()} Strategy Trades"
            temp_df = pd.DataFrame([[strategy_title]])
            temp_df.to_excel(writer, sheet_name='All Trades', startrow=startrow, index=False, header=False)
            startrow += 2
            
            # Write trades data
            if not trades.empty:
                trades.to_excel(writer, sheet_name='All Trades', startrow=startrow, index=False)
                startrow += len(trades) + 3
            else:
                no_trades_df = pd.DataFrame([['No trades executed']])
                no_trades_df.to_excel(writer, sheet_name='All Trades', startrow=startrow, index=False, header=False)
                startrow += 3
    
    output.seek(0)
    return output

def create_overview_excel(all_stocks_results):
    """
    Create overview Excel file with stock-wise grouping for better readability
    """
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        # Stock-wise grouping in overview sheet
        startrow = 0
        
        for stock_name, stock_results in all_stocks_results.items():
            # Write stock header
            stock_header = f"{stock_name} -->"
            temp_df = pd.DataFrame([[stock_header]])
            temp_df.to_excel(writer, sheet_name='Multi-Stock Overview', startrow=startrow, index=False, header=False)
            startrow += 2
            
            # Prepare stock data
            stock_data = []
            for strategy_name, (trades, metrics, balance) in stock_results.items():
                stock_data.append({
                    'Stock': stock_name,
                    'Strategy': metrics['Strategy'],
                    'Total Return %': metrics['Total Return %'],
                    'Total Trades': metrics['Total Trades'],
                    'Winning Trades': metrics['Winning Trades'],
                    'Win Rate %': metrics['Win Rate %'],
                    'Average Return %': metrics['Average Return %'],
                    'Average Max Profit %': metrics['Average Max Profit %'],
                    'Sharpe Ratio': metrics['Sharpe Ratio'],
                    'Final Capital': metrics['Final Capital']
                })
            
            stock_df = pd.DataFrame(stock_data)
            stock_df.to_excel(writer, sheet_name='Multi-Stock Overview', startrow=startrow, index=False)
            startrow += len(stock_df) + 3
        
        # Best strategy per stock
        best_strategies = []
        for stock_name, stock_results in all_stocks_results.items():
            best_strategy = max(stock_results.keys(), 
                              key=lambda x: stock_results[x][1]['Total Return %'])
            best_return = stock_results[best_strategy][1]['Total Return %']
            best_trades = stock_results[best_strategy][1]['Total Trades']
            best_win_rate = stock_results[best_strategy][1]['Win Rate %']
            
            best_strategies.append({
                'Stock': stock_name,
                'Best Strategy': best_strategy.replace('_', ' ').title(),
                'Best Return %': best_return,
                'Total Trades': best_trades,
                'Win Rate %': best_win_rate
            })
        
        best_df = pd.DataFrame(best_strategies)
        best_df.to_excel(writer, sheet_name='Best Strategy Per Stock', index=False)
    
    output.seek(0)
    return output

# Streamlit App
def main():
    st.title("Turtle Trading Backtest App-Modified")
    st.markdown("*Upload multiple stocks and compare exit strategies across your portfolio*")
    
    st.sidebar.header("User Inputs")
    uploaded_files = st.sidebar.file_uploader(
        "Upload Stock Files", 
        type=['csv', 'xls', 'xlsx'], 
        accept_multiple_files=True,
        help="Upload multiple stock data files to analyze them all at once"
    )
    initial_capital = st.sidebar.number_input("Initial Investment Amount (per stock)", min_value=0, value=100000, step=1000)

    if uploaded_files:
        st.info(f"📁 {len(uploaded_files)} files uploaded successfully!")
        
        # Process all files
        all_stocks_data = {}
        all_stocks_results = {}
        
        with st.spinner("Processing all files..."):
            for file in uploaded_files:
                stock_name = get_stock_name(file.name)
                df = load_nse_csv_data(file)
                if df is not None:
                    all_stocks_data[stock_name] = df
                    
                    # Run all strategies for this stock
                    strategies = ['20_day_low', '10_day_low', '1_3_rr', 'trailing_stop', 'ema_exit']
                    stock_results = {}
                    
                    for strategy in strategies:
                        trades, metrics, balance_df = backtest_turtle_strategy(df, initial_capital, strategy)
                        if trades is not None:
                            stock_results[strategy] = (trades, metrics, balance_df)
                    
                    all_stocks_results[stock_name] = stock_results

        if all_stocks_results:
            # Create tabs - Overview + Individual stocks
            tab_names = ['📊 Overview'] + [f"📈 {stock}" for stock in all_stocks_results.keys()]
            tabs = st.tabs(tab_names)
            
            # Overview Tab
            with tabs[0]:
                st.subheader("Multi-Stock Performance Overview")
                st.markdown("*Strategy-focused view for better decision making*")
                
                # Strategy-first grouping for UI display
                strategies = ['20_day_low', '10_day_low', '1_3_rr', 'trailing_stop', 'ema_exit']
                strategy_display_names = ['20-Day Low', '10-Day Low', '1:3 Risk-Reward', 'Trailing Stop (6%)', 'EMA Exit (15-day)']
                
                for strategy, display_name in zip(strategies, strategy_display_names):
                    st.markdown(f"### 📈 {display_name} Strategy")
                    strategy_data = []
                    
                    for stock_name, stock_results in all_stocks_results.items():
                        if strategy in stock_results:
                            trades, metrics, balance = stock_results[strategy]
                            strategy_data.append({
                                'Stock': stock_name,
                                'Total Return %': f"{metrics['Total Return %']:.2f}%",
                                'Total Trades': metrics['Total Trades'],
                                'Win Rate %': f"{metrics['Win Rate %']:.2f}%",
                                'Avg Return %': f"{metrics['Average Return %']:.2f}%",
                                'Final Capital': f"₹{metrics['Final Capital']:,.0f}"
                            })
                    
                    if strategy_data:
                        strategy_df = pd.DataFrame(strategy_data)
                        st.dataframe(strategy_df, use_container_width=True)
                    st.markdown("---")
                
                # Best strategy summary
                st.subheader("🏆 Best Strategy Per Stock")
                best_summary = []
                for stock_name, stock_results in all_stocks_results.items():
                    best_strategy = max(stock_results.keys(), 
                                      key=lambda x: stock_results[x][1]['Total Return %'])
                    best_return = stock_results[best_strategy][1]['Total Return %']
                    best_summary.append({
                        'Stock': stock_name,
                        'Best Strategy': best_strategy.replace('_', ' ').title(),
                        'Return %': f"{best_return:.2f}%"
                    })
                
                best_summary_df = pd.DataFrame(best_summary)
                st.dataframe(best_summary_df, use_container_width=True)
                
                # Download overview
                overview_excel = create_overview_excel(all_stocks_results)
                st.download_button(
                    "📥 Download Multi-Stock Overview",
                    overview_excel,
                    file_name=f"multi_stock_overview_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

            # Individual Stock Tabs
            for idx, (stock_name, stock_results) in enumerate(all_stocks_results.items(), 1):
                with tabs[idx]:
                    st.subheader(f"{stock_name} - Strategy Comparison")
                    
                    # Stock-specific comparison table
                    stock_comparison = []
                    for strategy_name, (trades, metrics, balance) in stock_results.items():
                        stock_comparison.append({
                            'Strategy': metrics['Strategy'],
                            'Total Return %': f"{metrics['Total Return %']:.2f}%",
                            'Total Trades': metrics['Total Trades'],
                            'Win Rate %': f"{metrics['Win Rate %']:.2f}%",
                            'Avg Return %': f"{metrics['Average Return %']:.2f}%",
                            'Avg Max Profit %': f"{metrics['Average Max Profit %']:.2f}%",
                            'Final Capital': f"₹{metrics['Final Capital']:,.2f}"
                        })
                    
                    stock_comparison_df = pd.DataFrame(stock_comparison)
                    st.dataframe(stock_comparison_df, use_container_width=True)

                    # Strategy sub-tabs for this stock
                    strategy_names = ['20-Day Low', '10-Day Low', '1:3 Risk-Reward', 'Trailing Stop (6%)', 'EMA Exit (15-day)']
                    strategy_subtabs = st.tabs(strategy_names)
                    
                    strategies = ['20_day_low', '10_day_low', '1_3_rr', 'trailing_stop', 'ema_exit']
                    
                    for i, (strategy, strategy_display_name) in enumerate(zip(strategies, strategy_names)):
                        with strategy_subtabs[i]:
                            if strategy in stock_results:
                                trades, metrics, balance_df = stock_results[strategy]
                                
                                stock_df = all_stocks_data[stock_name]
                                st.write(f"**Period:** {stock_df.index[0].date()} to {stock_df.index[-1].date()}")
                                
                                # Metrics in columns
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric("Total Return", f"{metrics['Total Return %']:.2f}%")
                                    st.metric("Total Trades", metrics['Total Trades'])
                                with col2:
                                    st.metric("Win Rate", f"{metrics['Win Rate %']:.2f}%")
                                    st.metric("Avg Return", f"{metrics['Average Return %']:.2f}%")
                                with col3:
                                    st.metric("Final Capital", f"₹{metrics['Final Capital']:,.2f}")
                                    st.metric("Avg Max Profit", f"{metrics['Average Max Profit %']:.2f}%")

                                # Equity curve
                                st.subheader("Equity Curve")
                                st.line_chart(balance_df.set_index('date')['balance'])

                                # Trades table
                                st.subheader("Trade Details")
                                if not trades.empty:
                                    st.dataframe(trades, use_container_width=True)
                                else:
                                    st.write("No trades executed with this strategy.")

                    # AI Recommendations Tab
                    st.subheader("🤖 AI Strategy Recommendations")
                    
                    # Generate recommendations for this stock
                    if stock_name in all_stocks_data:
                        stock_characteristics = analyze_stock_characteristics(all_stocks_data[stock_name])
                        recommendations = generate_strategy_recommendations(stock_name, stock_characteristics, stock_results)
                        
                        if 'error' not in recommendations:
                            # Stock Profile
                            st.markdown("#### 📊 Stock Profile")
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Volatility", recommendations['stock_profile']['volatility_level'])
                            with col2:
                                st.metric("Gap Behavior", recommendations['stock_profile']['gap_behavior'])
                            with col3:
                                st.metric("Trend Quality", recommendations['stock_profile']['trend_quality'])
                            
                            # Primary Recommendation
                            st.markdown("#### 🎯 Primary Recommendation")
                            rec = recommendations['primary_recommendation']
                            st.success(f"**Strategy:** {rec['strategy']}")
                            st.info(f"**Confidence:** {rec['confidence']}")
                            st.write(f"**Reasoning:** {rec['reasoning']}")
                            st.write(f"**Historical Performance:** {rec['historical_performance']}")
                            
                            # Alternative Options
                            if recommendations['alternatives']:
                                st.markdown("#### 🔄 Alternative Options")
                                for alt in recommendations['alternatives']:
                                    st.write(f"• **{alt['strategy']}:** {alt['reasoning']}")
                            
                            # Warnings
                            if recommendations['warnings']:
                                st.markdown("#### ⚠️ Strategies to Avoid")
                                for warning in recommendations['warnings']:
                                    st.warning(f"**Avoid {warning['avoid_strategy']}:** {warning['reason']}")
                        else:
                            st.error("Unable to generate recommendations for this stock.")

                    # Download individual stock results with recommendations
                    stock_characteristics = analyze_stock_characteristics(all_stocks_data[stock_name])
                    stock_recommendations = generate_strategy_recommendations(stock_name, stock_characteristics, stock_results)
                    
                    individual_excel = create_individual_excel(all_stocks_data[stock_name], stock_results, stock_name, stock_recommendations)
                    st.download_button(
                        f"📥 Download {stock_name} Results + AI Recommendations",
                        individual_excel,
                        file_name=f"{stock_name}_turtle_analysis_with_AI_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key=f"download_{stock_name}"
                    )

if __name__ == "__main__":

    main()

