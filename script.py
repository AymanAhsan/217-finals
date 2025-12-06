import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression

def interpret_correlation(corr):
    """Interpret the strength and direction of a correlation coefficient."""
    if corr >= 0.5:
        return "strong positive relationship"
    elif corr >= 0.2:
        return "weak/moderate positive relationship"
    elif corr >= 0.0:
        return "very weak positive relationship"
    else:
        return "negative relationship"

def interepet_p_value(p):
    """Interpret the p-value for statistical significance."""
    if p < 0.01:
        return "highly statistically significant"
    elif p < 0.05:
        return "statistically significant"
    else:
        return "not statistically significant"

def analyze_and_print_correlations(df, x_col, y_col_10, x_label, control_groups):
    """Analyze correlations between a variable and earnings for different institution types."""
    
    print("\n" + "="*60)
    print(f"OVERALL CORRELATIONS (All institutions) - {x_label}")
    print("="*60)
    corr_overall_10, p_overall_10 = pearsonr(df[x_col], df[y_col_10])
    print(f"{x_label} vs Earnings (10 years): {corr_overall_10:.4f} - {interpret_correlation(corr_overall_10)}")
    print(f"  p-value: {p_overall_10:.2e} - {interepet_p_value(p_overall_10)}")
    
    # Store results for each control group
    results = {
        'overall': {'10yr': corr_overall_10, 'df': df}
    }
    
    # Analyze each control group
    for control_num, (control_df, control_name) in control_groups.items():
        print("\n" + "="*60)
        print(f"{control_name.upper()} INSTITUTIONS (CONTROL = {control_num})")
        print("="*60)
        print(f"Number of institutions: {len(control_df)}")
        
        if len(control_df) > 1:
            corr_10, p_10 = pearsonr(control_df[x_col], control_df[y_col_10])
            print(f"{x_label} vs Earnings (10 years): {corr_10:.4f} - {interpret_correlation(corr_10)}")
            print(f"  p-value: {p_10:.2e} - {interepet_p_value(p_10)}")
            
            results[control_num] = {'10yr': corr_10, 'df': control_df}
        else:
            print("Insufficient data for correlation")
            results[control_num] = {'10yr': None, 'df': control_df}
    
    print("\n" + "="*60)
    return results

def create_correlation_plots(results, x_col, y_col_10, x_label, y_label, title_prefix):
    """Create visualization plots for correlation analysis."""
    
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f'{title_prefix} vs Earnings Correlations by Institution Type', fontsize=16, fontweight='bold')
    
    # Overall - 10 years
    ax = axes[0]
    df = results['overall']['df']
    corr = results['overall']['10yr']
    if corr is not None:
        ax.scatter(df[x_col], df[y_col_10], alpha=0.5, s=20)
        z = np.polyfit(df[x_col], df[y_col_10], 1)
        p = np.poly1d(z)
        ax.plot(df[x_col], p(df[x_col]), "r--", linewidth=2)
        ax.set_title(f'Overall\nr={corr:.4f}', fontweight='bold')
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)
    
    # Public institutions
    plot_control_group(axes[1], results, 1, x_col, y_col_10, 'blue', x_label, y_label, 'Public')
    
    # Private Non-Profit institutions
    plot_control_group(axes[2], results, 2, x_col, y_col_10, 'orange', x_label, y_label, 'Private Non-Profit')
    
    # Private For-Profit institutions
    plot_control_group(axes[3], results, 3, x_col, y_col_10, 'red', x_label, y_label, 'Private For-Profit')
    
    plt.tight_layout()
    print(f"\nGraphs for {title_prefix} displayed.")
    plt.show()

def plot_control_group(ax, results, control_num, x_col, y_col, color, x_label, y_label, group_name):
    """Helper function to plot a single control group."""
    
    if control_num not in results:
        ax.text(0.5, 0.5, 'Insufficient Data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(f'{group_name}\nInsufficient Data', fontweight='bold')
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.3)
        return
    
    df = results[control_num]['df']
    corr = results[control_num]['10yr']
    
    if corr is not None and len(df) > 1:
        ax.scatter(df[x_col], df[y_col], alpha=0.5, s=20, color=color)
        z = np.polyfit(df[x_col], df[y_col], 1)
        p = np.poly1d(z)
        ax.plot(df[x_col], p(df[x_col]), "r--", linewidth=2)
        ax.set_title(f'{group_name}\nr={corr:.4f}', fontweight='bold')
    else:
        ax.text(0.5, 0.5, 'Insufficient Data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(f'{group_name}\nInsufficient Data', fontweight='bold')
    
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)

def linear_regression_predict(df, x_col, y_col):
    """Perform linear regression and predict y values based on x values."""
    model = LinearRegression()
    X = df[[x_col]].values
    y = df[y_col].values
    model.fit(X, y)
    y_pred = model.predict(X)
    print(f"Linear Regression Model: y = {model.coef_[0]:.4f} * x + {model.intercept_:.4f}")
    return y_pred

def plot_regression(df, x_col, y_col, y_pred, x_label, y_label, title):
    """Plot the regression results."""
    plt.figure(figsize=(8, 6))
    plt.scatter(df[x_col], df[y_col], alpha=0.5, s=20)
    plt.plot(df[x_col], y_pred, color='red', linestyle='--', linewidth=2)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.grid(True, alpha=0.3)
    plt.show()

def main():
    df = pd.read_csv('dataset.csv', usecols=[
        'ICLEVEL', 'CONTROL', 'COSTT4_A', 'MD_EARN_WNE_P10', 'ADM_RATE'
    ])
    
    # Filter for ICLEVEL = 1, which indicates 4-year institutions
    df = df[df['ICLEVEL'] == 1]
    
    # Convert columns to numeric, replacing non-numeric values with NaN
    df['COSTT4_A'] = pd.to_numeric(df['COSTT4_A'], errors='coerce')
    df['MD_EARN_WNE_P10'] = pd.to_numeric(df['MD_EARN_WNE_P10'], errors='coerce')
    df['ADM_RATE'] = pd.to_numeric(df['ADM_RATE'], errors='coerce')
    
    # Separate data by CONTROL values
    # control 1 is public institutions
    # control 2 is private non-profit institutions
    # control 3 is private for-profit institutions
    
    # ===== COST ANALYSIS =====
    print("\n" + "="*80)
    print("ANALYZING COST (COSTT4_A) vs EARNINGS")
    print("="*80)
    
    df_cost = df.dropna(subset=['COSTT4_A', 'MD_EARN_WNE_P10'])
    control_1_cost = df_cost[df_cost['CONTROL'] == 1]
    control_2_cost = df_cost[df_cost['CONTROL'] == 2]
    control_3_cost = df_cost[df_cost['CONTROL'] == 3]
    
    control_groups_cost = {
        1: (control_1_cost, 'Public'),
        2: (control_2_cost, 'Private Non-Profit'),
        3: (control_3_cost, 'Private For-Profit')
    }
    
    results_cost = analyze_and_print_correlations(
        df_cost, 'COSTT4_A', 'MD_EARN_WNE_P10',
        'Cost', control_groups_cost
    )
    
    create_correlation_plots(
        results_cost, 'COSTT4_A', 'MD_EARN_WNE_P10',
        'Annual Average Cost of Attendance', 'Median Earnings (10 years)', 'Cost'
    )
    
    # ===== ADMISSION RATE ANALYSIS =====
    print("\n" + "="*80)
    print("ANALYZING ADMISSION RATE (ADM_RATE) vs EARNINGS")
    print("="*80)
    
    df_adm = df.dropna(subset=['ADM_RATE', 'MD_EARN_WNE_P10'])
    control_1_adm = df_adm[df_adm['CONTROL'] == 1]
    control_2_adm = df_adm[df_adm['CONTROL'] == 2]
    control_3_adm = df_adm[df_adm['CONTROL'] == 3]
    
    control_groups_adm = {
        1: (control_1_adm, 'Public'),
        2: (control_2_adm, 'Private Non-Profit'),
        3: (control_3_adm, 'Private For-Profit')
    }
    
    results_adm = analyze_and_print_correlations(
        df_adm, 'ADM_RATE', 'MD_EARN_WNE_P10',
        'Admission Rate', control_groups_adm
    )
    
    create_correlation_plots(
        results_adm, 'ADM_RATE', 'MD_EARN_WNE_P10',
        'Admission Rate', 'Median Earnings (10 years)', 'Admission Rate'
    )

    # ===== LINEAR REGRESSION ANALYSIS FOR COST =====
    print("\n" + "="*80)
    print("LINEAR REGRESSION ANALYSIS: COST vs EARNINGS")
    print("="*80)
    y_pred_cost = linear_regression_predict(df_cost, 'COSTT4_A', 'MD_EARN_WNE_P10')
    plot_regression(
        df_cost, 'COSTT4_A', 'MD_EARN_WNE_P10', y_pred_cost,
        'Annual Average Cost of Attendance', 'Median Earnings (10 years)',
        'Linear Regression: Cost vs Earnings'
    )

    # ===== LINEAR REGRESSION ANALYSIS FOR ADMISSION RATE =====
    print("\n" + "="*80)
    print("LINEAR REGRESSION ANALYSIS: ADMISSION RATE vs EARNINGS")
    print("="*80)
    y_pred_adm = linear_regression_predict(df_adm, 'ADM_RATE', 'MD_EARN_WNE_P10')
    plot_regression(
        df_adm, 'ADM_RATE', 'MD_EARN_WNE_P10', y_pred_adm,
        'Admission Rate', 'Median Earnings (10 years)',
        'Linear Regression: Admission Rate vs Earnings'
    )
    

    
if __name__ == "__main__":
    main()