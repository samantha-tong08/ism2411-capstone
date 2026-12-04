"""
ISM2411 Capstone — Accounting (Accounts Payable) Analysis
Author: Samantha Tong
Date: 12/2/2026

Business Questions:
1. Which department spends the most on expensive things (anything over $5,000)?
2. Which vendors make up a big part of spending (10% or more) in almost every department, 
and which ones make up only a few departments?
3. Which payment terms (Net 15, 30, and 60) are more common in specific payment windows 
(days to pay ranges)?

AI Disclosure: I attest that this project was assisted with the use of generative AI (Claude and Gemini).
I used Claude to tell me how many rows were missing values/copies in the CLEAN section and calculate the percentages for questions 1 and 3 so I can answer my findings.
I used Gemini to help me reword my questions so they were clearer.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_accounting.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
# Reason: Columns have spaces and are capitalized, so if used, there can be errors
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Reason: Some rows have no invoice date and you can't attribute how much was spent in a day or month without that info
df = df.dropna(subset=["invoice_date"])

# Parse invoice_date — coerce bad dates to NaT
# Reason: Some rows have inconsistent date formats like 12/26/2025
df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")

# Fix amount: strip "$" and ",", convert to float
# Reason: Amount is read as a string but we need it to be a float so it is read as numbers
df["amount"] = df["amount"].str.replace("$", "", regex=False)
df["amount"] = df["amount"].str.replace(",", "", regex=False).astype(float)

# Exclude credits and refunds (negative amount)
# Reason: I wanna know how much was spent, so I have to exclude amounts that were never spent
df = df[df["amount"] >= 0]

# Remove impossible values that describe() reveals
# Reason: 9999 is a placeholder. Keeping it would skew the data and make it inaccurate
df = df[df["days_to_pay"] != 9999]

# Fill missing days_to_pay with median (low %, aggregate impact minimal)
# Reason: Using the median to fill missing values will not skew the data as much. Only 2% of the rows are missing this value
df["days_to_pay"] = df["days_to_pay"].fillna(df["days_to_pay"].median())

# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
# Reason: I wanna make sure that the same categories are not separated and read as different categories
df["expense_category"] = df["expense_category"].str.strip().str.title()
df["expense_category"] = df["expense_category"].replace(
    {"Office Suplies": "Office Supplies", "Sofware": "Software"}
)

# Remove duplicates
# Reason: About 40 rows are exact copies of each other so keeping them would skew the data
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["month"] = df["invoice_date"].dt.month
df["quarter"] = df["invoice_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nSpend by department:")
print(df.groupby("department")["amount"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which department spends the most on expensive things (anything over $5,000)?

expensive = df[df["amount"] > 5000]
dept_expensive = (
    expensive.groupby("department")["amount"].sum()
    .sort_values(ascending=False)
    .reset_index()
)

dept_expensive["amount_in_millions"] = dept_expensive["amount"] / 1_000_000
print("\nSpend on invoices over $5,000 by department:")
print(dept_expensive)

plt.figure(figsize=(9, 5))
sns.barplot(data=dept_expensive, x="department", y="amount_in_millions", color="#5947ce")
plt.title("Spending on Invoices Over $5,000, by Department")
plt.xlabel("Department")
plt.ylabel("Total Amount (millions of $)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("q1_expensive_by_department.png", dpi=150)
plt.show()

# Information Technology spent significantly more compared to other departments as they spent $4.34 million on invoices over $5,000 while the second ranked department was Marketing at $2.83 million.
# IT spent 68% over the department average which was $2.58 million.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which vendors make up a big part of spending (10% or more) in almost every department, and which ones make up only a few departments?
# "Almost every" would refer to more than 50% of the departments, so 4/6 or more

dept_vendor = df.groupby(["department", "vendor"])["amount"].sum().reset_index()

dept_total = dept_vendor.groupby("department")["amount"].transform("sum")

dept_vendor["share"] = dept_vendor["amount"] / dept_total

dept_vendor["big"] = dept_vendor["share"] >= 0.10
vendor_counts = (dept_vendor.groupby("vendor")["big"].sum().sort_values(ascending=False).reset_index(name="num_departments"))
print("\nDepartments where each vendor is 10%+ of spending:")
print(vendor_counts)

plt.figure(figsize=(9, 7))
sns.barplot(data=vendor_counts, x="num_departments", y="vendor", color="#5947ce")
plt.title("Departments Where Each Vendor Is 10%+ of Spending")
plt.xlabel("Number of Departments (out of 6)")
plt.ylabel("Vendor")
plt.xticks(range(0, 7))
plt.tight_layout()
plt.savefig("q2_vendor_departments_over_10pct.png", dpi=150)
plt.show()

# Only two vendors (Meridian Advisory and Northgate Counseling) make up 10% or more of the spending in almost every department, with 5 out of 6 departments spending on Meridian Advisory and 4 out of 6 departments spending on NorthGate Counseling. 
# 50% (3 out of 6) departments spent on Ledgerly Cloud and from Cobalt Software Co to Skyway Air Partners, only 1 to 2 departments spent on them.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Which payment terms (Net 15, 30, and 60) are more common in specific payment windows (days to pay ranges)?

windows = ["0-15", "16-30", "31-45", "46-60", "60+"]
df["payment_window"] = pd.cut(
    df["days_to_pay"], bins=[-1, 15, 30, 45, 60, float("inf")], labels=windows
)
print("\nNumber of invoices by payment term and days-to-pay window:")
print(pd.crosstab(df["payment_terms"], df["payment_window"]))

plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="payment_window", hue="payment_terms", order=windows, hue_order=["Net 15", "Net 30", "Net 60"])
plt.title("Invoices by Days-to-Pay Window and Payment Term")
plt.xlabel("Days to Pay Window")
plt.ylabel("Number of Invoices")
plt.legend(title="Payment Terms")
plt.tight_layout()
plt.savefig("q3_terms_by_payment_window.png", dpi=150)
plt.show()

# Net 15 invoices were mostly paid in 0-15 days with 48% paid, but it is still distributed more compared to Net 30 and Net 60. 
# 71% of Net 30 invoices were paid in 16-30 days and 72% of Net 60 invoices were paid in 46-60 days.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")