#!/usr/bin/env python3
"""
Data Analysis Script
Performs data cleaning, analysis, and visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

def load_data():
    """Load and return sample dataset"""
    # Generate sample data
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=100, freq='D')
    
    data = {
        'date': dates,
        'sales': np.random.normal(1000, 200, 100),
        'visitors': np.random.randint(500, 2000, 100),
        'conversion_rate': np.random.uniform(0.02, 0.05, 100),
        'region': np.random.choice(['North', 'South', 'East', 'West'], 100),
        'category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Books'], 100)
    }
    
    df = pd.DataFrame(data)
    return df

def clean_data(df):
    """Clean and preprocess the data"""
    print("Cleaning data...")
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Handle missing values
    df = df.fillna(df.mean(numeric_only=True))
    
    # Remove outliers (using IQR method)
    numeric_cols = ['sales', 'visitors', 'conversion_rate']
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
    
    print(f"Data cleaned. Shape: {df.shape}")
    return df

def analyze_data(df):
    """Perform statistical analysis"""
    print("\n=== Data Analysis ===")
    print(f"\nDataset Shape: {df.shape}")
    print(f"\nBasic Statistics:")
    print(df.describe())
    
    print(f"\nData Types:")
    print(df.dtypes)
    
    print(f"\nMissing Values:")
    print(df.isnull().sum())
    
    # Correlation analysis
    numeric_df = df.select_dtypes(include=[np.number])
    print(f"\nCorrelation Matrix:")
    print(numeric_df.corr())
    
    return df

def visualize_data(df):
    """Create visualizations"""
    print("\nGenerating visualizations...")
    
    # Create output directory
    os.makedirs('output', exist_ok=True)
    
    # 1. Sales over time
    plt.figure(figsize=(14, 6))
    plt.plot(df['date'], df['sales'], linewidth=2, color='#0ea5e9')
    plt.title('Sales Over Time', fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Sales ($)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('output/sales_over_time.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Sales by region
    plt.figure(figsize=(10, 6))
    region_sales = df.groupby('region')['sales'].mean().sort_values(ascending=False)
    colors = ['#0ea5e9', '#22c55e', '#f59e0b', '#ef4444']
    plt.bar(region_sales.index, region_sales.values, color=colors)
    plt.title('Average Sales by Region', fontsize=16, fontweight='bold')
    plt.xlabel('Region', fontsize=12)
    plt.ylabel('Average Sales ($)', fontsize=12)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('output/sales_by_region.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Correlation heatmap
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('output/correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Distribution of sales
    plt.figure(figsize=(10, 6))
    plt.hist(df['sales'], bins=20, color='#0ea5e9', edgecolor='black', alpha=0.7)
    plt.title('Sales Distribution', fontsize=16, fontweight='bold')
    plt.xlabel('Sales ($)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('output/sales_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Sales by category
    plt.figure(figsize=(10, 6))
    category_sales = df.groupby('category')['sales'].sum().sort_values(ascending=False)
    plt.barh(category_sales.index, category_sales.values, color='#0ea5e9')
    plt.title('Total Sales by Category', fontsize=16, fontweight='bold')
    plt.xlabel('Total Sales ($)', fontsize=12)
    plt.ylabel('Category', fontsize=12)
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig('output/sales_by_category.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Visualizations saved to 'output' directory")

def main():
    """Main function"""
    print("=" * 50)
    print("Data Analysis Project")
    print("=" * 50)
    
    # Load data
    df = load_data()
    
    # Clean data
    df = clean_data(df)
    
    # Analyze data
    df = analyze_data(df)
    
    # Visualize data
    visualize_data(df)
    
    print("\n" + "=" * 50)
    print("Analysis complete!")
    print("=" * 50)

if __name__ == "__main__":
    main()

