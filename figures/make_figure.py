import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Topic share of documents, by recommendation status (from the contingency table)
topics = [
    ("Story & Overall Quality",     26.8,  4.9),
    ("Value & Purchase Decision",   52.8, 66.0),
    ("Vague & Mixed",               17.2, 25.3),
    ("Technical Issues & Bugs",      0.4,  1.9),
    ("Action & Combat",              2.3,  1.6),
    ("Strategy & Building",          0.4,  0.2),
    ("Multiplayer & Online",         0.07, 0.08),
    ("Open World RPGs",              0.01, 0.00),
]
# sort by absolute gap, largest first
topics.sort(key=lambda t: abs(t[1] - t[2]), reverse=True)

labels = [t[0] for t in topics]
pos = np.array([t[1] for t in topics])
neg = np.array([t[2] for t in topics])
y = np.arange(len(labels))[::-1]
h = 0.38

POS, NEG = "#2E6F9E", "#D1603D"
fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=200)

ax.barh(y + h/2, pos, height=h, color=POS, label="Positive reviews")
ax.barh(y - h/2, neg, height=h, color=NEG, label="Negative reviews")

for yi, v in zip(y + h/2, pos):
    ax.text(v + 0.9, yi, f"{v:.1f}%", va="center", ha="left", fontsize=8, color=POS)
for yi, v in zip(y - h/2, neg):
    ax.text(v + 0.9, yi, f"{v:.1f}%", va="center", ha="left", fontsize=8, color=NEG)

ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9.5)
ax.set_xlabel("Share of reviews assigned to topic", fontsize=9.5)
ax.set_xlim(0, 76)
ax.tick_params(axis="x", labelsize=8.5)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.xaxis.grid(True, color="#E6E6E6", lw=0.8); ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)

ax.set_title("Dissatisfaction is expressed in terms of cost; satisfaction in terms of craft",
             fontsize=12, loc="left", pad=16, weight="semibold")
ax.text(0, 1.02, "Topic share by review sentiment, 67,679 Steam reviews  ·  \u03c7\u00b2 = 6,615.43, p < 0.001",
        transform=ax.transAxes, fontsize=9, color="#555555")
ax.legend(frameon=False, fontsize=9, loc="lower right")

plt.tight_layout()
plt.savefig("figures/topic_by_sentiment.png", bbox_inches="tight", facecolor="white")
print("saved figures/topic_by_sentiment.png")
