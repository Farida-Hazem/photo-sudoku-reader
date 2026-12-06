# ==== STEP 4: CLEAN CELLS AND FIND DIGITS ====
DIGIT_SIZE = 28


def binarize_grid(warped):
    """Adaptive threshold of the warped grid (ink = white)."""
    blurred = cv2.GaussianBlur(warped, (3, 3), 0)
    return cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 21, 10)


def remove_grid_lines(binary, cell=50):
    """Morphological opening with long thin kernels keeps only long horizontal / vertical
    strokes, i.e. the grid lines. Digits are shorter than 0.8 of a cell, so they survive.
    The lines (slightly dilated) are then subtracted from the image."""
    k = int(0.8 * cell)
    horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    lines = cv2.dilate(horiz | vert, np.ones((3, 3), np.uint8))
    clean = cv2.bitwise_and(binary, cv2.bitwise_not(lines))
    # small opening removes isolated noise pixels left over from the lines
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return clean, lines


def normalise_digit(mask):
    """Crop a binary digit to its bounding box and centre it in a 28x28 image
    (longest side scaled to 20 px, like MNIST). Returns float32 in [0, 1]."""
    ys, xs = np.nonzero(mask)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = 20.0 / max(h, w)
    crop = cv2.resize(crop, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    out = np.zeros((DIGIT_SIZE, DIGIT_SIZE), np.float32)
    y0, x0 = (DIGIT_SIZE - crop.shape[0]) // 2, (DIGIT_SIZE - crop.shape[1]) // 2
    out[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop / 255.0
    return out


def extract_digit(cell_mask):
    """Connected components inside one cleaned cell. The cell holds a digit if a component
    is large enough, tall enough and close to the cell centre. Returns 28x28 digit or None."""
    c = cell_mask.shape[0]
    n, labels, stats, cents = cv2.connectedComponentsWithStats(cell_mask, connectivity=8)
    # Components whose centre lies in the middle of the cell belong to the digit; a thin
    # stroke can break one digit into several pieces, so they are grouped together.
    parts = [i for i in range(1, n)
             if stats[i, 4] >= 8 and abs(cents[i][0] - c / 2) < 0.3 * c and abs(cents[i][1] - c / 2) < 0.3 * c]
    if not parts:
        return None
    keep = np.isin(labels, parts).astype(np.uint8) * 255
    ys, xs = np.nonzero(keep)
    h, w, area = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1, len(xs)
    # empty-cell test: the grouped ink must be big and tall enough to be a digit
    if area < 0.02 * c * c or h < 0.3 * c or w > 0.9 * c:
        return None
    return normalise_digit(keep)


def read_cells(warped, n=9):
    """Step 4 for the whole grid: returns list of 81 digit images (None = empty cell)
    and the cleaned binary image."""
    binary = binarize_grid(warped)
    cell = warped.shape[0] // n
    clean, _ = remove_grid_lines(binary, cell)
    digits = []
    for r in range(n):
        for c in range(n):
            digits.append(extract_digit(clean[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]))
    return digits, clean


# ==== STEP 5: TRAINING DIGITS ====
FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX,
         cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_COMPLEX_SMALL]


def render_digit(d, rng):
    """Render digit d with cv2.putText in a random font, size, thickness and slant,
    then add a small rotation, shift, Gaussian blur and noise, and binarize it the
    same way as the real cells."""
    canvas = np.full((64, 64), 255, np.uint8)
    font = FONTS[rng.integers(len(FONTS))] | (cv2.FONT_ITALIC if rng.random() < 0.15 else 0)
    scale = rng.uniform(1.4, 2.0) if font & 0xF not in (cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_COMPLEX_SMALL) \
        else rng.uniform(2.2, 3.0)
    thick = int(rng.integers(1, 5))
    (tw, th), _ = cv2.getTextSize(str(d), font, scale, thick)
    org = (int((64 - tw) / 2 + rng.integers(-3, 4)), int((64 + th) / 2 + rng.integers(-3, 4)))
    cv2.putText(canvas, str(d), org, font, scale, 0, thick, cv2.LINE_AA)
    M = cv2.getRotationMatrix2D((32, 32), rng.uniform(-6, 6), rng.uniform(0.9, 1.1))
    canvas = cv2.warpAffine(canvas, M, (64, 64), borderValue=255)
    canvas = cv2.GaussianBlur(canvas, (0, 0), rng.uniform(0.3, 1.5))
    canvas = np.clip(canvas + rng.normal(0, rng.uniform(2, 15), canvas.shape), 0, 255).astype(np.uint8)
    _, binary = cv2.threshold(canvas, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if binary.sum() == 0:
        return None
    return normalise_digit(binary)


def synthetic_digits(per_digit=1000, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for d in range(1, 10):
        made = 0
        while made < per_digit:
            img = render_digit(d, rng)
            if img is not None:
                X.append(img.ravel()); y.append(d); made += 1
    return np.array(X), np.array(y)


# ==== STEP 6: SOLVE AND DRAW ====
def solve_sudoku(grid):
    """Backtracking search on a 9x9 list-of-lists (0 = empty). Picks the empty cell with
    the fewest candidates first. Returns the solved grid or None if impossible."""
    g = [row[:] for row in grid]

    def ok_givens():
        for i in range(9):
            row = [v for v in g[i] if v]
            col = [g[r][i] for r in range(9) if g[r][i]]
            box = [g[3 * (i // 3) + a][3 * (i % 3) + b] for a in range(3) for b in range(3)
                   if g[3 * (i // 3) + a][3 * (i % 3) + b]]
            if len(row) != len(set(row)) or len(col) != len(set(col)) or len(box) != len(set(box)):
                return False
        return True

    def cands(r, c):
        used = set(g[r]) | {g[i][c] for i in range(9)} | \
               {g[3 * (r // 3) + a][3 * (c // 3) + b] for a in range(3) for b in range(3)}
        return [d for d in range(1, 10) if d not in used]

    def bt(depth=0):
        best = None
        for r in range(9):
            for c in range(9):
                if g[r][c] == 0:
                    cs = cands(r, c)
                    if best is None or len(cs) < len(best[2]):
                        best = (r, c, cs)
        if best is None:
            return True
        r, c, cs = best
        for d in cs:
            g[r][c] = d
            if bt(depth + 1):
                return True
        g[r][c] = 0
        return False

    if not ok_givens():
        return None
    return g if bt() else None


def draw_solution(photo_bgr, corners_full, given_grid, solved_grid, size=450):
    """Write the missing digits into a top-down 450x450 layer, warp that layer back with the
    inverse perspective transform and blend it onto the original photo."""
    cell = size // 9
    layer = np.zeros((size, size), np.uint8)
    for r in range(9):
        for c in range(9):
            if given_grid[r][c] == 0:
                txt = str(solved_grid[r][c])
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 1.3, 2)
                cv2.putText(layer, txt, (c * cell + (cell - tw) // 2, r * cell + (cell + th) // 2),
                            cv2.FONT_HERSHEY_DUPLEX, 1.3, 255, 2, cv2.LINE_AA)
    src = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], np.float32)
    Minv = cv2.getPerspectiveTransform(src, corners_full.astype(np.float32))
    h, w = photo_bgr.shape[:2]
    mask = cv2.warpPerspective(layer, Minv, (w, h)).astype(np.float32) / 255.0
    out = photo_bgr.astype(np.float32)
    colour = np.array([40, 60, 230], np.float32)       # red-ish in BGR
    out = out * (1 - mask[..., None]) + colour * mask[..., None]
    return out.astype(np.uint8)


# ==== STRETCH GOAL: CELL SIZE FROM THE FOURIER SPECTRUM ====
def fourier_cell_size(grid_mask, min_cycles=5):
    """Project the grid blob onto the x and y axes. Grid lines repeat every cell, so the
    projection is periodic; the strongest peak of its Fourier spectrum (ignoring the slow
    3-box pattern below min_cycles) gives the number of cells across the grid, and
    grid width / cycles gives the cell size in pixels."""
    ys, xs = np.nonzero(grid_mask)
    crop = grid_mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32) / 255
    out = {}
    for axis, label in ((0, "x"), (1, "y")):
        proj = crop.sum(axis=axis)
        spec = np.abs(np.fft.rfft(proj - proj.mean()))
        k = min_cycles + int(np.argmax(spec[min_cycles:len(spec) // 4]))
        out[label] = {"cycles": k, "cell_px": len(proj) / k, "spectrum": spec}
    return out
