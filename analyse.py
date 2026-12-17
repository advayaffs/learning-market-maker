"""Turns results/*.csv into the README tables and chart."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

d = pd.read_csv("results/policies.csv")
order = ["Patient", "Greedy", "Ignores crowd", "Fixed spread"]
key = ["flip", "high"]
for col in ("profit", "spread", "error", "given_up"):
    print(f"\n{col}\n" + d.groupby(key + ["policy"])[col].mean().unstack()[order].round(4).to_string())
wide = d.pivot_table(index=key + ["seed"], columns="policy", values="profit")
rows = []
for other in order[1:]:
    g = (wide["Patient"] - wide[other]).groupby(level=[0, 1])
    rows.append(pd.DataFrame({f"gain over {other}": g.mean(), f"{other} SE": g.std() / g.size() ** .5}))
gain = pd.concat(rows, axis=1)
print("\nPaired gain of the patient dealer\n" + gain.round(5).to_string())

base = wide.groupby(level=[0, 1]).mean().xs(.5, level="high")
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
for name, colour in (("Greedy", "#1f5fa8"), ("Ignores crowd", "#b5432a")):
    y = 100 * (base["Patient"] / base[name] - 1)
    ax.plot(base.index, y, marker="o", color=colour, lw=2.2)
    i, dx, dy = (0, 6, 14) if name == "Greedy" else (3, 10, 6)
    ax.annotate({"Greedy": "over a dealer who never\npays to learn", "Ignores crowd": "over a dealer who ignores\nhow informed the crowd is"}[name],
                (base.index[i], y.iloc[i]), xytext=(dx, dy), textcoords="offset points", color=colour)
ax.axhline(0, color="#999999", lw=1)
ax.set_xscale("log")
ax.set_xticks(base.index, [f"{100 * x:g}%" for x in base.index])
ax.minorticks_off()
ax.set(xlabel="Chance the true value switches, per step", ylabel="Extra profit of the best dealer (%)",
       title="Learning pays most when the truth lasts long enough to use it")
ax.margins(y=.25)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("value_of_learning.png")
