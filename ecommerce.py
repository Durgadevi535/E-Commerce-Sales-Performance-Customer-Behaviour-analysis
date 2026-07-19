import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import datetime as dt

# ── STEP 1: Load Data ─────────────────────────────────────
df = pd.read_csv("ecommerce_data.csv", encoding='ISO-8859-1')
print("Original Shape:", df.shape)
print(df.isnull().sum())

# ── STEP 2: Data Cleaning ─────────────────────────────────
# Remove missing CustomerID
df.dropna(subset=['CustomerID'], inplace=True)

# Fill missing Description
df['Description'] = df['Description'].fillna('No Description')

# Remove cancelled orders
df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]

# Remove negative quantity and price
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

# ── STEP 3: Create TotalPrice ─────────────────────────────
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

# ── STEP 4: Convert InvoiceDate to Datetime ───────────────
# Keep as datetime throughout — DO NOT convert back to string
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# ── STEP 5: Create Time Columns ───────────────────────────
df['Month']      = df['InvoiceDate'].dt.month
df['Month_Name'] = df['InvoiceDate'].dt.strftime('%b')
df['Year']       = df['InvoiceDate'].dt.year
df['DayOfWeek']  = df['InvoiceDate'].dt.day_name()
df['Hour']       = df['InvoiceDate'].dt.hour

# ── STEP 6: Export Clean File (format date only for CSV) ──
df_export = df.copy()
df_export['InvoiceDate'] = df_export['InvoiceDate'].dt.strftime('%Y-%m-%d')
df_export.to_csv("ecommerce_clean.csv", index=False)
print(f"\nClean data exported: {df.shape[0]} rows")

# ── Verify ────────────────────────────────────────────────
print("Columns:", df.columns.tolist())
print(df[['InvoiceDate','Month','Month_Name','Year','DayOfWeek']].head())

# ═══════════════════════════════════════════════════════════
# STEP 7: EDA & VISUALIZATIONS
# ═══════════════════════════════════════════════════════════

# ── Monthly Revenue Trend ─────────────────────────────────
monthly_revenue = df.groupby('Month')['TotalPrice'].sum()
monthly_revenue.plot(kind='line', figsize=(14,5), marker='o', color='steelblue')
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue (£)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ── Top 10 Best-Selling Products ──────────────────────────
top_products = df.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(10)
top_products_df = top_products.reset_index()
top_products_df.columns = ['Description', 'Quantity']

sns.barplot(x='Quantity', y='Description', hue='Description',
            data=top_products_df, palette='viridis', legend=False)
plt.title("Top 10 Best-Selling Products")
plt.xlabel("Total Quantity Sold")
plt.tight_layout()
plt.show()

# ── Top 10 Revenue-Generating Products ───────────────────
top_revenue = df.groupby('Description')['TotalPrice'].sum().sort_values(ascending=False).head(10)
top_revenue_df = top_revenue.reset_index()
top_revenue_df.columns = ['Description', 'TotalPrice']

sns.barplot(x='TotalPrice', y='Description', hue='Description',
            data=top_revenue_df, palette='magma', legend=False)
plt.title("Top 10 Revenue-Generating Products")
plt.xlabel("Total Revenue (£)")
plt.tight_layout()
plt.show()

# ── Sales by Country ──────────────────────────────────────
country_sales = df.groupby('Country')['TotalPrice'].sum().sort_values(ascending=False).head(10)
country_sales_df = country_sales.reset_index()
country_sales_df.columns = ['Country', 'TotalPrice']

sns.barplot(x='TotalPrice', y='Country', hue='Country',
            data=country_sales_df, palette='coolwarm', legend=False)
plt.title("Top 10 Countries by Revenue")
plt.xlabel("Total Revenue (£)")
plt.tight_layout()
plt.show()

# ── Revenue by Day of Week ────────────────────────────────
day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
day_sales = df.groupby('DayOfWeek')['TotalPrice'].sum().reindex(day_order)
day_sales_df = day_sales.reset_index()
day_sales_df.columns = ['DayOfWeek', 'TotalPrice']

sns.barplot(x='DayOfWeek', y='TotalPrice', hue='DayOfWeek',
            data=day_sales_df, palette='Blues_d', legend=False)
plt.title("Revenue by Day of Week")
plt.xlabel("Day")
plt.ylabel("Revenue (£)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ═══════════════════════════════════════════════════════════
# STEP 8: RFM ANALYSIS
# ═══════════════════════════════════════════════════════════

# InvoiceDate is still datetime here — snapshot_date works correctly
snapshot_date = df['InvoiceDate'].max() + dt.timedelta(days=1)
print(f"\nSnapshot Date: {snapshot_date}")

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,  # Recency
    'InvoiceNo'  : 'nunique',                                  # Frequency
    'TotalPrice' : 'sum'                                       # Monetary
}).reset_index()

rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

# ── RFM Scoring ───────────────────────────────────────────
rfm['R_Score'] = pd.qcut(rfm['Recency'],   4, labels=[4,3,2,1])
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 4, labels=[1,2,3,4])
rfm['M_Score'] = pd.qcut(rfm['Monetary'],  4, labels=[1,2,3,4])

rfm['RFM_Score'] = (rfm['R_Score'].astype(str) +
                    rfm['F_Score'].astype(str) +
                    rfm['M_Score'].astype(str))

# ── Customer Segmentation ─────────────────────────────────
def segment(row):
    score = int(row['R_Score']) + int(row['F_Score']) + int(row['M_Score'])
    if score >= 10:
        return 'Champions'
    elif score >= 7:
        return 'Loyal Customers'
    elif score >= 5:
        return 'At Risk'
    else:
        return 'Lost Customers'

rfm['Segment'] = rfm.apply(segment, axis=1)

print("\nSegment Distribution:")
print(rfm['Segment'].value_counts())
print("\nRFM Sample:")
print(rfm.head())

# ── Visualize Segments ────────────────────────────────────
sns.countplot(x='Segment', data=rfm, hue='Segment', palette='Set2',
              order=rfm['Segment'].value_counts().index, legend=False)
plt.title("Customer Segments (RFM)")
plt.xlabel("Segment")
plt.ylabel("Customer Count")
plt.tight_layout()
plt.show()

# ── Export RFM ────────────────────────────────────────────
rfm.to_csv("rfm_segments.csv", index=False)
print("\nrfm_segments.csv saved!")
print("✅ All done — no errors!")