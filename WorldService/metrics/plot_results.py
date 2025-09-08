import pandas as pd, matplotlib.pyplot as plt, pathlib
r=pathlib.Path("results")

df=pd.read_csv(r/"hypsometry.csv")
plt.bar(df.mode, df.sigma_mean)
plt.title("Slope σ by pipeline"); plt.ylabel("σ"); plt.xticks(rotation=30)
plt.savefig(r/"slope_bar.png",dpi=200); plt.close()

df2=pd.read_csv(r/"latency.csv")
box=df2.boxplot(column="ms",by="mode"); plt.ylabel("ms")
plt.savefig(r/"latency_box.png",dpi=200)
