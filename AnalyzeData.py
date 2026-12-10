from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1 Load dataset
df = pd.read_csv("data/dataset.csv")
print("Initial shape (rows, cols):", df.shape)
print("\nMissing values before cleaning:\n", df.isnull().sum())
print("Duplicate rows found:", df.duplicated().sum())

# 2. Remove and handle missing values
df = df.drop_duplicates().copy()
num_cols = df.select_dtypes(include=[np.number]).columns
cat_cols = df.select_dtypes(exclude=[np.number]).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    df[col] = df[col].fillna("Unknown")

print("\nShape after removing duplicates:", df.shape)
print("Missing values after cleaning:\n", df.isnull().sum().sum())

# 3. Feature creation, filtering, and sorting
df["revenue"] = df["price"] * df["quantity"]
high_value = df[df["revenue"] >= 1500].sort_values(by="revenue", ascending=False)
print("\nHigh-value records (revenue >= 1500) sorted descending:")
print(high_value[["order_id", "category", "region", "revenue", "rating"]])

# 4. Group and aggregate by category
category_summary = df.groupby("category", as_index=False).agg(
    orders=("order_id", "count"),
    total_revenue=("revenue", "sum"),
    avg_revenue=("revenue", "mean"),
    avg_rating=("rating", "mean"),
)
category_summary = category_summary.sort_values(by="total_revenue", ascending=False)
print("\nSummary by category:\n", np.round(category_summary.set_index("category"), 2))

# 5. Analyze relationships
corr_matrix = df[["price", "quantity", "rating", "revenue"]].corr()
print("\nCorrelation matrix:\n", np.round(corr_matrix, 2))

# 6. Visualizations
charts_dir = Path("outputs/charts")
charts_dir.mkdir(parents=True, exist_ok=True)

# Chart 1: Total revenue by category
plt.figure(figsize=(7.5, 4.5))
plt.bar(category_summary["category"], category_summary["total_revenue"], color="#2563eb")
plt.title("Total Revenue by Category")
plt.xlabel("Category")
plt.ylabel("Total Revenue")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(charts_dir / "revenue_by_category.png", dpi=150)
plt.close()

# Chart 2: Relationship between price and rating
plt.figure(figsize=(7, 4.5))
plt.scatter(df["price"], df["rating"], color="#0d9488", s=70)
plt.title("Price vs. Rating")
plt.xlabel("Price")
plt.ylabel("Rating")
plt.tight_layout()
plt.savefig(charts_dir / "price_vs_rating.png", dpi=150)
plt.close()

# 7. Save and written summary
df.to_csv("data/cleaned_dataset.csv", index=False)
top_cat = category_summary.iloc[0]
summary_md = f"""# Real-World Data Analysis Summary
- **Final Records Analyzed:** {len(df)} (after removing duplicates and imputing missing values)
- **Top Revenue Category:** {top_cat['category']} (${top_cat['total_revenue']:.2f} total)
- **Overall Average Rating:** {df['rating'].mean():.2f} / 5.0
- **Key Relationship:** Price vs. rating correlation is {corr_matrix.loc['price', 'rating']:.2f}, and price vs. revenue correlation is {corr_matrix.loc['price', 'revenue']:.2f}.
"""
Path("outputs/summary.md").write_text(summary_md, encoding="utf-8")
print("\nSaved cleaned CSV, charts in outputs/charts/, and outputs/summary.md.")