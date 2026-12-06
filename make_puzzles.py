"""Generate 20 printable Sudoku puzzles (unique solutions) in varied newspaper-like styles,
plus a ground-truth file for each (givens + solution)."""
import json
import random

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

random.seed(4603)

# ---------- Sudoku generation ----------
def candidates(g, i):
    r, c = divmod(i, 9)
    used = set(g[r * 9:(r + 1) * 9]) | set(g[c::9])
    br, bc = 3 * (r // 3), 3 * (c // 3)
    used |= {g[(br + a) * 9 + bc + b] for a in range(3) for b in range(3)}
    return [d for d in range(1, 10) if d not in used]


def count_solutions(g, limit=2):
    empties = [i for i in range(81) if g[i] == 0]
    if not empties:
        return 1
    i = min(empties, key=lambda k: len(candidates(g, k)))
    total = 0
    for d in candidates(g, i):
        g[i] = d
        total += count_solutions(g, limit)
        g[i] = 0
        if total >= limit:
            break
    return total


def fill(g):
    empties = [i for i in range(81) if g[i] == 0]
    if not empties:
        return True
    i = min(empties, key=lambda k: len(candidates(g, k)))
    ds = candidates(g, i)
    random.shuffle(ds)
    for d in ds:
        g[i] = d
        if fill(g):
            return True
    g[i] = 0
    return False


def make_puzzle(target_givens):
    sol = [0] * 81
    fill(sol)
    puz = sol[:]
    order = list(range(81))
    random.shuffle(order)
    for i in order:
        if sum(v > 0 for v in puz) <= target_givens:
            break
        keep = puz[i]
        puz[i] = 0
        if count_solutions(puz[:]) != 1:
            puz[i] = keep
    return puz, sol


# ---------- Fonts ----------
pdfmetrics.registerFont(TTFont("DejaVuSans", "fonts/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", "fonts/DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DejaVuSerif-Bold", "fonts/DejaVuSerif-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DejaVuSansMono-Bold", "fonts/DejaVuSansMono-Bold.ttf"))
FONTS = ["Helvetica", "Helvetica-Bold", "Times-Roman", "Times-Bold", "Courier-Bold",
         "DejaVuSans", "DejaVuSans-Bold", "DejaVuSerif-Bold", "DejaVuSansMono-Bold"]

# ---------- Styles: 20 puzzles, each a different look ----------
styles = []
for k in range(20):
    styles.append({
        "font": FONTS[k % len(FONTS)],
        "size_cm": [15, 13, 14, 12, 16][k % 5],
        "outer_pt": [3.0, 2.0, 2.5][k % 3],
        "box_pt": [2.0, 1.6, 2.4, 1.8][k % 4],
        "cell_pt": [0.6, 0.4, 0.8, 0.5][k % 4],
        "shaded": k in (6, 13, 18),          # alternate 3x3 boxes in light grey
        "digit_frac": [0.62, 0.55, 0.68, 0.58][k % 4],
        "givens": [26, 30, 24, 33, 28][k % 5],
    })

puzzles = []
c = canvas.Canvas("sudoku_puzzles_print.pdf", pagesize=A4)
W, H = A4
for k, st in enumerate(styles):
    pid = f"P{k + 1:02d}"
    puz, sol = make_puzzle(st["givens"])
    split = "train" if k < 15 else "test"
    puzzles.append({"id": pid, "split": split, "font": st["font"],
                    "givens": "".join(map(str, puz)), "solution": "".join(map(str, sol))})

    size = st["size_cm"] * cm
    x0, y0 = (W - size) / 2, (H - size) / 2 + 1 * cm
    step = size / 9
    if st["shaded"]:
        c.setFillGray(0.88)
        for br in range(3):
            for bc in range(3):
                if (br + bc) % 2 == 1:
                    c.rect(x0 + bc * 3 * step, y0 + (2 - br) * 3 * step, 3 * step, 3 * step, stroke=0, fill=1)
        c.setFillGray(0)
    for i in range(10):
        w = st["outer_pt"] if i in (0, 9) else st["box_pt"] if i % 3 == 0 else st["cell_pt"]
        c.setLineWidth(w)
        c.line(x0 + i * step, y0, x0 + i * step, y0 + size)
        c.line(x0, y0 + i * step, x0 + size, y0 + i * step)
    fs = step * st["digit_frac"]
    c.setFont(st["font"], fs)
    for idx, v in enumerate(puz):
        if v:
            r, col = divmod(idx, 9)
            cx = x0 + (col + 0.5) * step
            cy = y0 + (8 - r + 0.5) * step - fs * 0.35
            c.drawCentredString(cx, cy, str(v))
    c.showPage()
c.save()

json.dump(puzzles, open("ground_truth.json", "w"), indent=1)
with open("ground_truth.csv", "w") as f:
    f.write("id,split,font,givens_81_digits_0_is_empty,solution_81_digits\n")
    for p in puzzles:
        f.write(f"{p['id']},{p['split']},{p['font']},{p['givens']},{p['solution']}\n")
for p in puzzles:
    print(p["id"], p["split"], p["font"], sum(ch != "0" for ch in p["givens"]), "givens")
