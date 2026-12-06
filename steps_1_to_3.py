# ==== STEP 1: PREPROCESS ====
def preprocess(img_bgr, max_side=1200):
    """Resize, grayscale, Gaussian smoothing, adaptive threshold.
    Returns (resized_bgr, gray, blurred, thresh). thresh: grid lines/digits = white (255)."""
    h, w = img_bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Adaptive (local) threshold: each pixel is compared with the Gaussian-weighted mean
    # of its 15x15 neighbourhood, so uneven lighting/shadows do not break the result.
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 15, 5)
    return img_bgr, gray, blurred, thresh


# ==== STEP 2: FIND THE GRID ====
def count_cell_holes(comp_mask, bbox_area):
    """Number of enclosed holes (cells) in a component. A Sudoku grid has 81;
    the outline of the page edge has only 1."""
    contours, hier = cv2.findContours(comp_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0
    min_area = 0.2 * bbox_area / 81          # ignore tiny holes, e.g. inside digits
    return sum(1 for c, h in zip(contours, hier[0])
               if h[3] != -1 and cv2.contourArea(c) > min_area)


def largest_component(thresh, candidates=6):
    """Connected components: all grid lines touch each other, so the grid is one large
    connected blob. The page edge against the table can be an even larger blob, so among
    the biggest components we keep the one with the most cell-sized holes."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    if n <= 1:
        return np.zeros_like(thresh)
    order = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:candidates]
    best, best_holes = order[0], -1
    for i in order:
        x, y, w, h = stats[i, :4]
        comp = np.where(labels[y:y + h, x:x + w] == i, 255, 0).astype(np.uint8)
        holes = count_cell_holes(comp, w * h)
        if holes > best_holes:
            best, best_holes = i, holes
    return np.where(labels == best, 255, 0).astype(np.uint8)


def _normalise(rho, theta):
    # Represent every line with theta in [0, pi) and allow negative rho.
    if theta >= np.pi:
        theta -= np.pi
        rho = -rho
    return rho, theta


def _intersect(l1, l2):
    """Intersection of two lines given as (rho, theta): solve the 2x2 system
    x*cos(t) + y*sin(t) = rho."""
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    x, y = np.linalg.solve(A, np.array([r1, r2]))
    return np.array([x, y], dtype=np.float32)


def hough_corners(grid_mask, angle_tol_deg=30):
    """Canny edges on the grid blob -> Hough line transform -> outermost horizontal and
    vertical lines -> their 4 intersections.
    Returns (corners or None, edges, grid_lines, border_lines)."""
    edges = cv2.Canny(grid_mask, 50, 150)
    # Thicken the 1-px edges slightly (dilation) so a slightly slanted line still
    # collects its votes in one (rho, theta) bin of the Hough accumulator.
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(grid_mask)
    if len(xs) == 0:
        return None, edges, [], []
    size = min(xs.max() - xs.min(), ys.max() - ys.min())
    cx, cy = xs.mean(), ys.mean()
    # A line needs votes from at least 40% of the grid size to count.
    raw = cv2.HoughLines(edges, 1, np.pi / 180, threshold=max(30, int(0.4 * size)))
    if raw is None:
        return None, edges, [], []
    lines = [_normalise(r, t) for r, t in raw[:, 0]]

    tol = np.deg2rad(angle_tol_deg)
    vertical = [(r, t) for r, t in lines if t < tol or t > np.pi - tol]
    horizontal = [(r, t) for r, t in lines if abs(t - np.pi / 2) < tol]
    lines = vertical + horizontal          # diagonal lines are ignored
    if len(vertical) < 2 or len(horizontal) < 2:
        return None, edges, lines, []

    # Position of each line where it crosses the blob's centre row / column.
    def x_at_cy(l):
        r, t = l
        return (r - cy * np.sin(t)) / np.cos(t)

    def y_at_cx(l):
        r, t = l
        return (r - cx * np.cos(t)) / np.sin(t)

    left, right = min(vertical, key=x_at_cy), max(vertical, key=x_at_cy)
    top, bottom = min(horizontal, key=y_at_cx), max(horizontal, key=y_at_cx)
    border = [left, right, top, bottom]
    if x_at_cy(right) - x_at_cy(left) < 0.5 * size or y_at_cx(bottom) - y_at_cx(top) < 0.5 * size:
        return None, edges, lines, border
    pts = [_intersect(top, left), _intersect(top, right),
           _intersect(bottom, right), _intersect(bottom, left)]
    if any(p is None for p in pts):
        return None, edges, lines, border
    return np.array(pts, dtype=np.float32), edges, lines, border


def harris_corners(grid_mask):
    """Fallback: Harris corner response on the grid blob; keep the strongest corners
    closest to each of the 4 extreme directions (top-left, top-right, ...)."""
    resp = cv2.cornerHarris(np.float32(grid_mask), blockSize=5, ksize=3, k=0.04)
    ys, xs = np.nonzero(resp > 0.01 * resp.max())
    if len(xs) < 4:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    s, d = pts.sum(axis=1), pts[:, 0] - pts[:, 1]
    return np.array([pts[np.argmin(s)], pts[np.argmax(d)],
                     pts[np.argmax(s)], pts[np.argmin(d)]], dtype=np.float32)


def order_corners(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def find_grid(thresh):
    """Returns dict with grid mask, edges, Hough lines, corners and which method worked."""
    mask = largest_component(thresh)
    corners, edges, lines, border = hough_corners(mask)
    method = "hough"
    if corners is None:
        corners, method = harris_corners(mask), "harris"
    if corners is not None:
        corners = order_corners(corners)
    else:
        method = "failed"
    return {"mask": mask, "edges": edges, "lines": lines, "border": border,
            "corners": corners, "method": method}


# ==== STEP 3: RECTIFY AND SPLIT ====
def warp_grid(gray, corners, size=450):
    """Perspective transform: map the 4 corners to a size x size square (top-down view)."""
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners, dst)
    warped = cv2.warpPerspective(gray, M, (size, size))
    return warped, M


def split_cells(warped, n=9):
    """Split the square grid into n*n equal cells (row-major list of 81 images)."""
    step = warped.shape[0] // n
    return [warped[r * step:(r + 1) * step, c * step:(c + 1) * step]
            for r in range(n) for c in range(n)]
